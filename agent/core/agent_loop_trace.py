"""Loop 观测载荷的统一构建位置；事件不决定审批和执行结果。"""
from __future__ import annotations

from agent.types.events import LoopEvent
from agent.types.model_usage import normalized_usage
from agent.types.perception.trace import ModelCallSnapshot, response_metadata


class AgentLoopTrace:
    def __init__(self, events, perception):
        self.events = events
        self.perception = perception

    def emit(self, type_, turn_id, session, session_key, **data):
        self.events.publish(LoopEvent(
            type=type_, turn_id=turn_id, session_id=session.session_id,
            session_key=session_key, data=data,
        ))

    def model_response(self, turn_id, session, session_key, iteration, response, *, preview_chars):
        self.emit(
            "llm_response", turn_id, session, session_key, iteration=iteration,
            text_preview=response.text[:preview_chars],
            tool_calls=[{"name": call.name, "arguments": call.arguments} for call in response.tool_calls],
            finish_reason=response.finish_reason, usage=response.usage,
        )

    def record_model_call(self, turn_id, iteration, *, attempt, model, started, finished, response, error):
        """重试也会消耗时间和用量，每次实际请求都单独记一笔。"""
        usage = dict(response.usage or {}) if response is not None else {}
        input_tokens, output_tokens = normalized_usage(usage)
        self.perception.record_model_call(turn_id, iteration, ModelCallSnapshot(
            attempt=attempt, provider=getattr(model, "name", None),
            model=getattr(model, "model_name", None), started_at=started,
            finished_at=finished, duration_ms=max(0, int((finished - started) * 1000)),
            usage=usage, input_token_count=input_tokens, output_token_count=output_tokens,
            error=error, **response_metadata(response),
        ))

    def tool_start(self, request, context, fact_id):
        self.events.publish(LoopEvent(
            type="tool_call_start", turn_id=context.turn_id, session_id=context.session_id,
            session_key=context.session_key,
            data={"tool_call_id": fact_id, "name": request.name, "arguments": request.arguments},
        ))

    def tool_result(self, record, context, *, decision=None):
        data = {
            "tool_call_id": record.tool_call_id, "name": record.tool_name,
            "ok": record.ok, "effect_state": record.effect_state, "result_preview": record.text[:self.events.config.tool_preview_chars],
            "error": record.error_text, "duration_ms": record.duration_ms,
        }
        if decision is not None:
            data["permission"] = decision.to_trace_dict()
        self.events.publish(LoopEvent(
            type="tool_call_result", turn_id=record.turn_id, session_id=record.session_id,
            session_key=context.session_key, data=data,
        ))
