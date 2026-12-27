"""每次请求只发布一份调用记录，供会话、模型和观察页面共用。"""
from copy import deepcopy
import time
import uuid

from agent.types.conversation import ToolCall


def _published_output(name, result):
    """落库的一份结果。成功且只有结构化字段时，补上给模型看的 text。"""
    output = dict(result.output) if isinstance(result.output, dict) else {}
    text = output.get("text") if isinstance(output.get("text"), str) else ""
    fields = {key: value for key, value in output.items() if key != "text"}
    if result.ok and not text and fields:
        from agent.core.prompt.renderers import render_tool_result
        text = render_tool_result(name, fields)
    output["text"] = text
    return output


class ActionTrace:
    def __init__(self, trace, request, invocation):
        self.trace, self.request, self.invocation = trace, request, invocation
        self.fact_id = uuid.uuid4().hex
        self.started_at = int(time.time() * 1000)
        trace.tool_start(request, invocation, self.fact_id)

    def finish(self, result, effect, *, decision=None):
        request, invocation = self.request, self.invocation
        fact_id, created_at = self.fact_id, self.started_at
        finished_at = int(time.time() * 1000)
        record = ToolCall(
            tool_call_id=fact_id, session_id=invocation.session_id,
            turn_id=invocation.turn_id, tool_name=request.name,
            arguments_json=request.arguments if isinstance(request.arguments, dict) else {},
            status="success" if result.ok else "error", created_at=created_at,
            finished_at=finished_at, duration_ms=max(0, finished_at - created_at),
            result_json=_published_output(request.name, result), error_text=result.error,
            provider_tool_call_id=request.id or fact_id,
            pending_mutation=result.pending_mutation, effect_state=effect,
            readback_reference=result.readback_reference,
        )
        self.trace.tool_result(record, invocation, decision=decision)
        if request.name.startswith("memory_"):
            from agent.core.memory.memory_trace import trace_operation
            mutation = record.pending_mutation.model_dump(mode="json") if record.pending_mutation else None
            stored_result = deepcopy(record.result_json)
            with trace_operation(request.name, inputs=dict(arguments=request.arguments,
                    source_ref="tool:" + fact_id), source_refs=("tool:" + fact_id,),
                    turn_ids=(invocation.turn_id,)) as evidence:
                evidence.update(status="succeeded" if record.ok else "failed", error=record.error_text,
                    outputs=dict(result=stored_result, content=record.text, pending_mutation=mutation,
                                 source_ref="tool:" + record.tool_call_id))
        return record
