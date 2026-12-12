"""从 Agent 使用的公开接口验证工具执行，不访问外部服务。"""
from threading import Event
from types import SimpleNamespace

import pytest

from agent.core.storage.sqlite.runtime_storage import RuntimeStorage
from agent.core.tools.module import Tools
from agent.types.action.policy import ToolPolicy
from agent.types.model import ToolCallRequest
from agent.types.tools import ActionContract, ToolCallResult, ToolInvocationContext
from tests.agent_fakes import ToolSet


@pytest.fixture
def storage(tmp_path):
    return RuntimeStorage.open(tmp_path / "agent.db")


@pytest.fixture
def tools(storage):
    tools = Tools(database=storage.db)
    yield tools
    tools.stop()


def install(tools, calls, *, wait=None, **policy):
    def execute(args, *, context):
        calls.append(args)
        if wait:
            wait.wait(2)
        return ToolCallResult(output={"text": "已执行"})

    contract = ActionContract(ToolPolicy(when_to_use="测试", when_not_to_use="线上", **policy))
    tools.load(ToolSet(SimpleNamespace(name="demo", description="测试工具", action_contract=contract,
        parameters={"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]},
        execute=execute)))
    tools.prepare()


def invoke(tools, turn="t", actor="u"):
    return tools.bind(ToolInvocationContext(turn_id=turn, actor_id=actor))


def request(n=1, identity="one", raw=""):
    return ToolCallRequest(name="demo", id=identity, arguments={"n": n}, arguments_raw=raw)


def test_validate_before_dispatch_and_count_across_iterations(tools):
    calls = []
    install(tools, calls, max_calls_per_turn=1)
    turn = invoke(tools)
    typo = request()
    typo.arguments["extra"] = True
    bad = turn.execute([typo, request("1"), request(raw="{"), request(raw='{"n": 2}'),
                        ToolCallRequest(name="missing")])
    assert all(not call.ok and call.effect_state == "blocked" for call in bad)
    assert turn.execute([request()])[0].text == "已执行"
    assert turn.execute([request()])[0].error_text == "max_calls_per_turn"
    assert calls == [{"n": 1}]


@pytest.mark.parametrize("policy", [
    {"permission": "user"}, {"permission": "owner"}, {"permission": "admin"},
    {"risk": "high"}, {"risk": "critical"}, {"requires_approval": True},
])
def test_unauthorized_calls_are_never_dispatched(tools, policy):
    calls = []
    install(tools, calls, effect="write", **policy)
    turn = invoke(tools, actor="" if policy.get("permission") == "user" else "u")
    assert turn.execute([request()])[0].effect_state == "blocked"
    assert not calls


def test_write_dedup_survives_reopening_database(tools, storage):
    calls = []
    install(tools, calls, effect="write")
    first = invoke(tools).execute([request()])[0]
    assert first.ok and first.provider_tool_call_id == "one"
    reopened = Tools(database=RuntimeStorage.open(storage.db.path).db)
    try:
        install(reopened, calls, effect="write")
        duplicate = invoke(reopened).execute([request(2), request(identity="two")])
        assert all(call.error_text == "duplicate_write" for call in duplicate)
        assert invoke(reopened, turn="next").execute([request()])[0].ok
        assert invoke(reopened, actor="other").execute([request()])[0].ok
        assert len(calls) == 3
    finally:
        reopened.stop()


def test_write_timeout_is_unknown_and_never_retried(tools, storage):
    calls, wait = [], Event()
    install(tools, calls, effect="write", wait=wait, timeout_s=0.05)
    try:
        assert invoke(tools).execute([request()])[0].effect_state == "unknown"
    finally:
        wait.set()
    assert invoke(tools, turn="next").execute([request()])[0].effect_state == "blocked"
    with storage.db.read() as conn:
        assert conn.execute("SELECT status FROM action_writes").fetchall() == [("unknown",)]
    assert calls == [{"n": 1}]


def test_notify_blocks_even_direct_requests(tools):
    calls = []
    install(tools, calls)
    turn = tools.bind(ToolInvocationContext(), toolset="notify")
    assert turn.snapshot.schemas == ()
    assert not turn.execute([request()])[0].ok
    assert not calls


def test_manual_write_is_immediate_and_requires_this_turn_hash(tools, storage, tmp_path):
    from agent.core.memory.memory import Memory
    from agent.types.memory.scope import IdentityScope

    memory = Memory(storage, SimpleNamespace(get=lambda: None), root=tmp_path / "memory", project_root=tmp_path)
    tools.load(memory)
    tools.prepare()
    scope = IdentityScope(tenant_id="cli", user_id="u")
    def bind(turn):
        return tools.bind(ToolInvocationContext(turn_id=turn, memory_scope=scope, actor_id="u",
                                                source_message_id="message"))
    read = ToolCallRequest(name="memory_edit", arguments={"operation": "manual_get"})
    turn = bind("first")
    current = turn.execute([read])[0]
    assert current.ok, current.error_text
    write = ToolCallRequest(name="memory_edit", arguments={
        "operation": "manual_replace", "expected_hash": current.result_json["hash"],
        "content": "# 个人手册\n喜欢短回答。", "reason": "用户要求更新偏好",
    })
    assert not bind("other").execute([write])[0].ok
    result = turn.execute([write])[0]
    assert result.ok, result.error_text
    assert "喜欢短回答" in bind("next").execute([read])[0].result_json["content"]
