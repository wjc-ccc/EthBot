"""完整 Agent 入口的提交和部分原文回归。"""
from types import SimpleNamespace

from agent.core.gateway.session_key import build_session_key
from agent.types.channel import InboundEvent, SessionSource
from agent.types.model import ModelResponse, ToolCallRequest
from tests.agent_fakes import make_agent


def test_freeze_failure_still_saves_one_user_message_and_releases_memory(session_store):
    activity = []

    class Memory:
        def activity(self, scope, *, running, session_id=None):
            activity.append(running)

        def freeze(self, scope, *, session_id, query):
            raise RuntimeError("无法读取记忆")

        def after_commit(self, turn):
            activity.append(turn.status)

    agent = make_agent(model=SimpleNamespace(), store=session_store, memory=Memory())
    source = SessionSource(user_id="owner")
    result = agent.run_turn(build_session_key(source), InboundEvent(text="问题", source=source))

    assert not result.completed and result.error == "无法读取记忆"
    assert result.final_text == "处理失败，请稍后重试。"
    stored = session_store.get_session(result.session_id)
    assert [(msg.role, msg.content_text) for msg in stored.messages] == [
        ("user", "问题"), ("assistant", result.final_text),
    ]
    assert activity == [True, "failed", False]


def test_commit_failure_keeps_model_answer_and_does_not_notify(session_store):
    observed = []

    class Memory:
        def activity(self, scope, *, running, session_id=None):
            observed.append(running)

        def freeze(self, scope, *, session_id, query):
            return None

        def record_exposure(self, *args, **kwargs):
            pass

        def after_commit(self, turn):
            raise AssertionError("提交失败不能发提炼通知")

    model = SimpleNamespace(chat=lambda *args, **kwargs: ModelResponse(text="完整答案"))
    agent = make_agent(model=model, store=session_store, memory=Memory())
    session_store.commit_turn = lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("disk unavailable"))
    source = SessionSource(user_id="owner")
    result = agent.run_turn(build_session_key(source), InboundEvent(text="问题", source=source))
    assert result.final_text == "完整答案"
    assert result.persistence_error == "disk unavailable"
    assert observed == [True, False]


def test_truncated_raw_output_is_committed_without_executing_partial_tools(session_store):
    model = SimpleNamespace(chat=lambda *args, **kwargs: ModelResponse(
        text="模型未完成的原始文本", finish_reason="length",
        tool_calls=[ToolCallRequest(id="partial", name="unknown", arguments={})]))
    agent = make_agent(model=model, store=session_store)
    source = SessionSource(user_id="owner")
    result = agent.run_turn(build_session_key(source), InboundEvent(text="问题", source=source))
    assert not result.completed and result.final_text == "model_output_truncated"
    stored = session_store.get_session(result.session_id)
    partial = next(message for message in stored.messages if message.source_type == "failed_turn_partial")
    assert partial.content_text == "模型未完成的原始文本" and partial.status == "failed"
    assert stored.tool_calls == []
