"""验证 Action 权限模式（5 Mode）与整工具级 allow/deny 优先级引擎。"""
import json
from types import SimpleNamespace

import pytest

from agent.core.action.permission import PermissionManager
from agent.core.action.rules import parse_rule
from agent.core.agent_loop_trace import AgentLoopTrace
from agent.core.event_bus import EventBus
from agent.core.perception.perception_trace import PerceptionTrace
from agent.core.storage.sqlite.runtime_storage import RuntimeStorage
from agent.core.tools.module import Tools
from agent.types.action.permission import ApprovalResponse, PermissionConfig
from agent.types.action.policy import ToolPolicy
from agent.types.builtin_tools import (
    BashToolPolicy,
    EditFileToolPolicy,
    MemoryEditToolPolicy,
    ReadFileToolPolicy,
    ScheduleToolPolicy,
)
from agent.types.model import ToolCallRequest
from agent.types.runtime import RuntimeConfig
from agent.types.tools import ActionContract, ToolCallResult, ToolInvocationContext
from tests.agent_fakes import ToolSet


def _policy(effect="read", *, category=None, risk="low", requires_approval=False, permission="any"):
    payload = dict(
        when_to_use="测试用途",
        when_not_to_use="非测试用途",
        effect=effect,
        risk=risk,
        requires_approval=requires_approval,
        permission=permission,
    )
    if category is not None:
        payload["category"] = category
    return ToolPolicy(**payload)


def _invocation(actor="u", role="user"):
    return ToolInvocationContext(turn_id="t1", actor_id=actor, role=role)


def _req(name="demo", arguments=None):
    return ToolCallRequest(id="call-1", name=name, arguments=arguments or {})


@pytest.mark.parametrize(
    "mode, policy_kwargs, expected",
    [
        # default 模式：只读与免审 domain 放行；edit/shell/高风险/需审批进入 ask
        ("default", {"effect": "read", "category": "read"}, "allow"),
        ("default", {"effect": "write", "category": "domain"}, "allow"),
        ("default", {"effect": "write", "category": "domain", "requires_approval": True}, "ask"),
        ("default", {"effect": "write", "category": "edit", "requires_approval": True}, "ask"),
        ("default", {"effect": "write", "category": "shell", "requires_approval": True}, "ask"),
        ("default", {"effect": "read", "category": "read", "risk": "high"}, "ask"),
        # acceptEdits 模式：自动放行文件编辑，但 bash 与高风险仍需 ask
        ("acceptEdits", {"effect": "read", "category": "read"}, "allow"),
        ("acceptEdits", {"effect": "write", "category": "domain"}, "allow"),
        ("acceptEdits", {"effect": "write", "category": "edit", "requires_approval": True}, "allow"),
        ("acceptEdits", {"effect": "write", "category": "edit", "risk": "high", "requires_approval": True}, "ask"),
        ("acceptEdits", {"effect": "write", "category": "shell", "requires_approval": True}, "ask"),
        # plan 模式：仅允许只读，任何写操作（含免审 domain 写）一律 deny
        ("plan", {"effect": "read", "category": "read"}, "allow"),
        ("plan", {"effect": "read", "category": "read", "risk": "high"}, "ask"),
        ("plan", {"effect": "write", "category": "domain"}, "deny"),
        ("plan", {"effect": "write", "category": "edit", "requires_approval": True}, "deny"),
        ("plan", {"effect": "write", "category": "shell", "requires_approval": True}, "deny"),
        # dontAsk 模式：未授权需审批操作直接 deny，不挂起询问
        ("dontAsk", {"effect": "read", "category": "read"}, "allow"),
        ("dontAsk", {"effect": "write", "category": "domain"}, "allow"),
        ("dontAsk", {"effect": "write", "category": "edit", "requires_approval": True}, "deny"),
        ("dontAsk", {"effect": "write", "category": "shell", "requires_approval": True}, "deny"),
        # bypassPermissions 模式：跳过默认审批与 plan 限制，全部放行
        ("bypassPermissions", {"effect": "read", "category": "read"}, "allow"),
        ("bypassPermissions", {"effect": "write", "category": "edit", "requires_approval": True}, "allow"),
        ("bypassPermissions", {"effect": "write", "category": "shell", "requires_approval": True}, "allow"),
        ("bypassPermissions", {"effect": "write", "category": "domain", "risk": "critical"}, "allow"),
    ],
)
def test_permission_mode_fallback_matrix(mode, policy_kwargs, expected):
    manager = PermissionManager(PermissionConfig(default_mode=mode))
    decision = manager.evaluate(_req("edit_file"), _policy(**policy_kwargs), _invocation())
    assert decision.behavior == expected
    assert decision.mode == mode


def test_deny_always_beats_allow_and_bypass_permissions():
    manager = PermissionManager(
        PermissionConfig(
            default_mode="bypassPermissions",
            allow=("bash", "*"),
            deny=("Bash",),
        )
    )
    decision = manager.evaluate(
        _req("bash"),
        _policy("write", category="shell", requires_approval=True),
        _invocation(),
    )
    assert decision.behavior == "deny"
    assert decision.source == "rule"
    assert decision.matched_rule is not None
    assert decision.matched_rule.raw == "Bash"
    assert decision.matched_rule.tool == "bash"


def test_plan_mode_blocks_write_even_when_tool_is_in_allow_rules():
    manager = PermissionManager(
        PermissionConfig(
            default_mode="plan",
            allow=("edit_file", "bash"),
        )
    )
    decision = manager.evaluate(
        _req("edit_file"),
        _policy("write", category="edit", requires_approval=True),
        _invocation(),
    )
    assert decision.behavior == "deny"
    assert decision.source == "mode"


def test_allow_rule_grants_write_in_default_and_dont_ask_modes():
    for mode in ("default", "acceptEdits", "dontAsk"):
        manager = PermissionManager(PermissionConfig(default_mode=mode, allow=("bash",)))
        decision = manager.evaluate(
            _req("bash"),
            _policy("write", category="shell", requires_approval=True),
            _invocation(),
        )
        assert decision.behavior == "allow"
        assert decision.source == "rule"
        assert decision.matched_rule is not None
        assert decision.matched_rule.tool == "bash"


def test_wildcard_rule_matches_any_tool():
    manager = PermissionManager(PermissionConfig(default_mode="dontAsk", allow=("*",)))
    decision = manager.evaluate(
        _req("bind_mailbox"),
        _policy("write", category="domain", requires_approval=True),
        _invocation(),
    )
    assert decision.behavior == "allow"
    assert decision.matched_rule is not None and decision.matched_rule.tool == "*"


@pytest.mark.parametrize("raw", ["", "   ", "bad tool", "bash()", "*(foo)"])
def test_parse_rule_rejects_invalid_syntax(raw):
    with pytest.raises(ValueError):
        parse_rule(raw, effect="allow")


def test_accept_edits_respects_workspace_and_additional_directories(tmp_path):
    workspace = tmp_path / "repo"
    extra = tmp_path / "shared"
    outside = tmp_path / "outside"
    workspace.mkdir()
    extra.mkdir()
    outside.mkdir()

    manager = PermissionManager(
        PermissionConfig(
            default_mode="acceptEdits",
            additional_directories=(str(extra),),
        ),
        workspace_root=workspace,
    )
    edit_policy = EditFileToolPolicy.action_contract.policy

    inside_decision = manager.evaluate(
        _req("edit_file", {"file_path": str(workspace / "a.py")}),
        edit_policy,
        _invocation(),
    )
    assert inside_decision.behavior == "allow"

    extra_decision = manager.evaluate(
        _req("edit_file", {"file_path": str(extra / "b.py")}),
        edit_policy,
        _invocation(),
    )
    assert extra_decision.behavior == "allow"

    outside_decision = manager.evaluate(
        _req("edit_file", {"file_path": str(outside / "c.py")}),
        edit_policy,
        _invocation(),
    )
    assert outside_decision.behavior == "ask"
    assert outside_decision.suggested_rule is not None


def test_specifier_deny_and_allow_rules_for_path_and_business_tools(tmp_path):
    workspace = tmp_path / "repo"
    workspace.mkdir()
    manager = PermissionManager(
        PermissionConfig(
            default_mode="default",
            allow=("edit_file(/src/**/*.py)", "schedule(add:prompt)"),
            deny=("read_file(**/.env)", "memory_edit(card_delete)"),
        ),
        workspace_root=workspace,
    )

    assert (
        manager.evaluate(
            _req("read_file", {"file_path": str(workspace / "sub" / ".env")}),
            ReadFileToolPolicy.action_contract.policy,
            _invocation(),
        ).behavior
        == "deny"
    )
    assert (
        manager.evaluate(
            _req("edit_file", {"file_path": str(workspace / "src" / "core" / "a.py")}),
            EditFileToolPolicy.action_contract.policy,
            _invocation(),
        ).behavior
        == "allow"
    )
    assert (
        manager.evaluate(
            _req("edit_file", {"file_path": str(workspace / "README.md")}),
            EditFileToolPolicy.action_contract.policy,
            _invocation(),
        ).behavior
        == "ask"
    )
    assert (
        manager.evaluate(
            _req("memory_edit", {"operation": "card_delete"}),
            MemoryEditToolPolicy.action_contract.operations["card_delete"],
            _invocation(),
        ).behavior
        == "deny"
    )
    assert (
        manager.evaluate(
            _req("schedule", {"action": "add", "kind": "prompt"}),
            ScheduleToolPolicy.action_contract.policy,
            _invocation(),
        ).behavior
        == "allow"
    )


def test_bash_engine_combines_allow_deny_and_bypass_protection():
    bash_policy = BashToolPolicy.action_contract.policy
    manager = PermissionManager(
        PermissionConfig(
            default_mode="default",
            allow=("bash(git status *)", "bash(pytest *)"),
            deny=("bash(rm -rf *)",),
        )
    )

    assert manager.evaluate(_req("bash", {"command": "git status && pytest -q"}), bash_policy, _invocation()).behavior == "allow"

    ask_decision = manager.evaluate(_req("bash", {"command": "git status && whoami"}), bash_policy, _invocation())
    assert ask_decision.behavior == "ask"
    assert ask_decision.suggested_rule == "bash(git status *)"

    deny_decision = manager.evaluate(_req("bash", {"command": "git status && rm -rf /"}), bash_policy, _invocation())
    assert deny_decision.behavior == "deny"
    assert deny_decision.matched_rule is not None and deny_decision.matched_rule.raw == "bash(rm -rf *)"

    # 即使在 bypassPermissions 下，嵌套在命令替换里的 deny 依然必须拦截
    bypass_manager = PermissionManager(
        PermissionConfig(
            default_mode="bypassPermissions",
            allow=("bash",),
            deny=("bash(rm -rf *)",),
        )
    )
    bypass_denied = bypass_manager.evaluate(
        _req("bash", {"command": 'echo "$(rm -rf /)"'}),
        bash_policy,
        _invocation(),
    )
    assert bypass_denied.behavior == "deny"


def test_static_three_layer_merge_and_immutable_lower_deny(tmp_path):
    workspace = tmp_path / "repo"
    data_root = tmp_path / "data"
    extra_project = tmp_path / "extra_project"
    extra_local = tmp_path / "extra_local"
    (workspace / ".ethbot").mkdir(parents=True)
    data_root.mkdir()
    extra_project.mkdir()
    extra_local.mkdir()

    # Layer 1: project
    (workspace / ".ethbot" / "permissions.json").write_text(
        json.dumps(
            {
                "default_mode": "plan",
                "deny": ["read_file(**/.env)"],
                "allow": ["bash(git status *)"],
                "additional_directories": [str(extra_project)],
            }
        ),
        encoding="utf-8",
    )
    # Layer 2: local (data_root + permissions.local.json)
    (data_root / "permissions.json").write_text(
        json.dumps(
            {
                "default_mode": "acceptEdits",
                "allow": ["bash(pytest *)"],
                "additional_directories": [str(extra_local)],
            }
        ),
        encoding="utf-8",
    )
    (workspace / ".ethbot" / "permissions.local.json").write_text(
        json.dumps({"deny": ["bash(rm -rf *)"]}),
        encoding="utf-8",
    )
    # Layer 3: config（即使切到 bypassPermissions + allow read_file，也不能消除 project 层 deny）
    manager = PermissionManager(
        PermissionConfig(
            default_mode="bypassPermissions",
            allow=("read_file",),
        ),
        workspace_root=workspace,
        data_root=data_root,
    )
    assert manager.mode == "bypassPermissions"
    assert [r.source for r in manager.deny_rules] == ["project", "local"]
    assert [r.source for r in manager.allow_rules] == ["project", "local", "config"]
    assert extra_project.resolve() in manager.additional_directories
    assert extra_local.resolve() in manager.additional_directories

    env_denied = manager.evaluate(
        _req("read_file", {"file_path": str(workspace / ".env")}),
        ReadFileToolPolicy.action_contract.policy,
        _invocation(),
    )
    assert env_denied.behavior == "deny"
    assert env_denied.matched_rule is not None and env_denied.matched_rule.source == "project"


@pytest.mark.parametrize(
    "content",
    [
        "{not valid json",
        json.dumps(["not", "an", "object"]),
        json.dumps({"unknown_key": 1}),
        json.dumps({"allow": ["bash()"]}),
    ],
)
def test_invalid_permission_file_fails_fast(tmp_path, content):
    workspace = tmp_path / "repo"
    (workspace / ".ethbot").mkdir(parents=True)
    (workspace / ".ethbot" / "permissions.json").write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        PermissionManager(workspace_root=workspace)


def test_missing_explicit_permissions_file_fails_fast(tmp_path):
    with pytest.raises(ValueError, match="不存在"):
        PermissionManager(
            PermissionConfig(permissions_file="missing.json"),
            workspace_root=tmp_path,
        )


def test_single_shot_approver_and_trace_observability(tmp_path):
    storage = RuntimeStorage.open(tmp_path / "agent.db")
    calls = []
    seen_requests = []

    class FakeApprover:
        def __init__(self, responses):
            self._responses = iter(responses)

        def approve(self, req):
            seen_requests.append(req)
            outcome = next(self._responses)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

    def execute(args, *, context):
        calls.append(args)
        return ToolCallResult(output={"text": "ok", "n": args["n"]})

    events = EventBus()
    sub = events.subscribe()
    trace = AgentLoopTrace(events, PerceptionTrace())
    approver = FakeApprover(
        [
            ApprovalResponse(approved=True, reason="用户确认一次"),
            ApprovalResponse(approved=False, reason="本次拒绝执行"),
            RuntimeError("审批通道断开"),
        ]
    )
    manager = PermissionManager(PermissionConfig(default_mode="default"), approver=approver)
    tools = Tools(trace=trace, database=storage.db, permissions=manager)
    contract = ActionContract(_policy("write", category="shell", requires_approval=True))
    tools.load(
        ToolSet(
            SimpleNamespace(
                name="bash",
                description="测试命令",
                action_contract=contract,
                parameters={"type": "object", "properties": {"n": {"type": "integer"}, "command": {"type": "string"}}, "required": ["n"]},
                execute=execute,
            )
        )
    )
    tools.prepare()

    try:
        turn = tools.bind(_invocation())
        # 第 1 次：审批通过 -> 放行执行，且不污染工具 result_json
        r1 = turn.execute([ToolCallRequest(id="c1", name="bash", arguments={"n": 1, "command": "pytest -q"})])[0]
        assert r1.ok and r1.effect_state == "succeeded"
        assert "permission" not in r1.result_json
        # 第 2 次：非 session 记忆，仍再次触发审批并被拒绝 -> blocked，result_json 带 permission 审计信息
        r2 = turn.execute([ToolCallRequest(id="c2", name="bash", arguments={"n": 2, "command": "pytest -q"})])[0]
        assert not r2.ok and r2.effect_state == "blocked"
        assert "本次拒绝执行" in (r2.error_text or "")
        assert r2.result_json["permission"]["behavior"] == "deny"
        assert r2.result_json["permission"]["source"] == "approver"
        # 第 3 次：审批器异常 -> fail-closed 拒绝
        r3 = turn.execute([ToolCallRequest(id="c3", name="bash", arguments={"n": 3, "command": "pytest -q"})])[0]
        assert not r3.ok and r3.effect_state == "blocked"
        assert "审批调用失败" in (r3.error_text or "")
        assert len(seen_requests) == 3
        assert seen_requests[0].suggested_rule == "bash(pytest *)"
        assert calls == [{"n": 1, "command": "pytest -q"}]

        result_events = [e for e in list(sub.queue) if e.type == "tool_call_result"]
        assert len(result_events) == 3
        assert result_events[0].data["permission"]["behavior"] == "allow"
        assert result_events[0].data["permission"]["source"] == "approver"
        assert result_events[1].data["permission"]["behavior"] == "deny"
        assert result_events[2].data["permission"]["behavior"] == "deny"
    finally:
        tools.stop()


def test_unapproved_ask_without_approver_records_ask_in_trace_and_suggests_rule(tmp_path):
    storage = RuntimeStorage.open(tmp_path / "agent.db")
    events = EventBus()
    sub = events.subscribe()
    trace = AgentLoopTrace(events, PerceptionTrace())
    tools = Tools(trace=trace, database=storage.db, permissions=PermissionManager(PermissionConfig(default_mode="default")))
    contract = ActionContract(_policy("write", category="shell", requires_approval=True))
    tools.load(
        ToolSet(
            SimpleNamespace(
                name="bash",
                description="测试命令",
                action_contract=contract,
                parameters={"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
                execute=lambda args, *, context: ToolCallResult(output={"text": "ok"}),
            )
        )
    )
    tools.prepare()
    try:
        turn = tools.bind(_invocation())
        rec = turn.execute([ToolCallRequest(id="c1", name="bash", arguments={"command": "git commit -m 'hi'"})])[0]
        assert not rec.ok and rec.effect_state == "blocked"
        assert "approval_required" in (rec.error_text or "")
        assert "bash(git commit *)" in (rec.error_text or "")
        assert rec.result_json["permission"]["behavior"] == "ask"
        assert rec.result_json["permission"]["suggested_rule"] == "bash(git commit *)"
        evt = next(e for e in list(sub.queue) if e.type == "tool_call_result")
        assert evt.data["permission"]["behavior"] == "ask"
    finally:
        tools.stop()


def test_turn_tools_blocks_without_reserving_writes_and_respects_role_boundary(tmp_path):
    storage = RuntimeStorage.open(tmp_path / "agent.db")
    calls = []

    def execute(args, *, context):
        calls.append(args)
        return ToolCallResult(output={"text": "已执行"})

    def make_tools(config, *, permission="any", category="shell", requires_approval=True):
        tools = Tools(database=storage.db, permissions=PermissionManager(config))
        contract = ActionContract(
            _policy("write", category=category, requires_approval=requires_approval, permission=permission)
        )
        tools.load(
            ToolSet(
                SimpleNamespace(
                    name="demo",
                    description="测试工具",
                    action_contract=contract,
                    parameters={"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]},
                    execute=execute,
                )
            )
        )
        tools.prepare()
        return tools

    # 1. default 模式下被 ask 拦截：不执行、不记入 action_writes
    t_default = make_tools(PermissionConfig(default_mode="default"))
    try:
        turn = t_default.bind(_invocation())
        blocked = turn.execute([ToolCallRequest(id="c1", name="demo", arguments={"n": 1})])[0]
        assert not blocked.ok and blocked.effect_state == "blocked"
        assert "approval_required" in (blocked.error_text or "")
        assert not calls
        with storage.db.read() as conn:
            assert conn.execute("SELECT COUNT(*) FROM action_writes").fetchone()[0] == 0
    finally:
        t_default.stop()

    # 2. allow 规则放行后正常执行
    t_allow = make_tools(PermissionConfig(default_mode="default", allow=("demo",)))
    try:
        turn = t_allow.bind(_invocation())
        ok_call = turn.execute([ToolCallRequest(id="c2", name="demo", arguments={"n": 1})])[0]
        assert ok_call.ok and ok_call.effect_state == "succeeded"
        assert calls == [{"n": 1}]
    finally:
        t_allow.stop()

    # 3. 即使 bypassPermissions 也不能绕过身份角色硬鉴权（admin）
    t_admin = make_tools(PermissionConfig(default_mode="bypassPermissions"), permission="admin")
    try:
        turn = t_admin.bind(_invocation(role="user"))
        denied = turn.execute([ToolCallRequest(id="c3", name="demo", arguments={"n": 2})])[0]
        assert not denied.ok and denied.effect_state == "blocked"
        assert denied.error_text == "permission_denied"
        assert calls == [{"n": 1}]
    finally:
        t_admin.stop()


def test_runtime_config_from_dict_parses_permissions():
    config = RuntimeConfig.from_dict(
        {
            "use_memory": False,
            "permissions": {
                "default_mode": "acceptEdits",
                "allow": ["bash"],
                "deny": ["write_file"],
            },
        }
    )
    assert config.permissions is not None
    assert config.permissions.default_mode == "acceptEdits"
    assert config.permissions.allow == ("bash",)
    assert config.permissions.deny == ("write_file",)
