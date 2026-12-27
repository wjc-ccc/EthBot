"""每轮对话共用一个 TurnTools。按请求顺序检查、调用和记录。"""
from collections import Counter
from contextvars import copy_context
from dataclasses import replace
import hashlib
import json
import logging

from jsonschema import Draft202012Validator

from agent.types.action.permission import PermissionDecision
from agent.types.tools import ToolCallResult, ToolSnapshot
from .permission import PermissionManager
from .policy import check_request
from .trace import ActionTrace


def _block_error(decision: PermissionDecision) -> str:
    """将权限拦截结论转为回注模型的错误文本。"""
    prefix = "approval_required" if decision.behavior == "ask" else "permission_denied"
    message = f"{prefix}: {decision.reason}" if decision.reason else prefix
    if decision.behavior == "ask" and decision.suggested_rule:
        return f"{message}（可配置允许规则: {decision.suggested_rule}）"
    return message


class TurnTools:
    def __init__(self, entries, invocation, *, trace, database, pool, schemas, permissions=None):
        self.snapshot = ToolSnapshot(schemas)
        self._tools = entries
        self._context = replace(invocation, read_versions={})
        self._trace, self._database, self._pool = trace, database, pool
        self._validators = {}
        for schema in schemas:
            function = schema["function"]
            self._validators[function["name"]] = Draft202012Validator(function["parameters"])
        self._permissions = permissions if permissions is not None else PermissionManager()
        self._calls = Counter()
        self._pending_cards = set()
        self._writes = set()

    def execute(self, requests):
        return tuple(self._execute_one(request) for request in requests)

    def _execute_one(self, request):
        trace = ActionTrace(self._trace, request, self._context)
        name, args = request.name, request.arguments
        tool = self._tools.get(name)
        if tool is None:
            return trace.finish(ToolCallResult(ok=False, error=f"工具不存在: {name}"), "blocked")
        decision = None
        try:
            policy = check_request(request, tool, self._validators[name], self._context, self._calls[name])
            decision = self._permissions.evaluate(request, policy, self._context)
            if decision.behavior == "ask":
                decision = self._permissions.resolve(decision, request, self._context)
            if decision.behavior != "allow":
                return trace.finish(
                    ToolCallResult(
                        ok=False,
                        error=_block_error(decision),
                        output={"permission": decision.to_trace_dict()},
                    ),
                    "blocked",
                    decision=decision,
                )
            write = policy.effect == "write" and not policy.deferred_commit
            if write:
                self._reserve(request, trace.fact_id)
        except ValueError as exc:
            return trace.finish(ToolCallResult(ok=False, error=str(exc)), "blocked", decision=decision)

        self._calls[name] += 1
        context = replace(self._context, read_versions=self._context.read_versions.copy())
        future = self._pool.submit(copy_context().run, tool.execute, args, context=context)
        try:
            result = future.result(timeout=policy.timeout_s)
            if not isinstance(result, ToolCallResult):
                raise TypeError("工具返回值必须是 ToolCallResult")
            contract = getattr(tool, "action_contract", None)
            if result.ok and contract and contract.output_schema is not None:
                Draft202012Validator(contract.output_schema).validate(result.output)
        except Exception as exc:
            future.cancel()
            logging.getLogger(__name__).exception("工具执行异常 tool=%s", name)
            error = "工具执行超时" if isinstance(exc, TimeoutError) else f"工具执行异常: {exc}"
            if write:
                error += "，写入结果未知，请核实后再操作"
            return trace.finish(
                ToolCallResult(ok=False, error=error),
                "unknown" if write else "failed",
                decision=decision,
            )

        effect = "succeeded" if result.ok else "failed"
        if write and self._database is not None:
            with self._database.write() as conn:
                conn.execute("UPDATE action_writes SET status=? WHERE call_id=?", (effect, trace.fact_id))
        if result.ok and result.pending_mutation:
            card = result.pending_mutation.card_id
            if card in self._pending_cards:
                return trace.finish(
                    ToolCallResult(ok=False, error="本轮已暂存该卡片修改"),
                    "blocked",
                    decision=decision,
                )
            self._pending_cards.add(card)
            effect = "pending"
        if result.ok:
            self._context.read_versions.update(result.read_versions)
        return trace.finish(result, effect, decision=decision)

    def _reserve(self, request, call_id):
        # 调用前先登记，超时或进程退出时保留 unknown，跨轮也不自动重试。
        raw = json.dumps(request.arguments, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(raw.encode()).hexdigest()
        key = (request.name, digest)
        if self._database is None:
            if key in self._writes:
                raise ValueError("duplicate_write")
            self._writes.add(key)
            return
        ctx = self._context
        with self._database.write() as conn:
            if conn.execute(
                "SELECT 1 FROM action_writes WHERE scope_key=? AND tool_name=? AND args_digest=? "
                "AND status='unknown'", (ctx.scope_key, *key)
            ).fetchone():
                raise ValueError("写入结果未知，禁止重复执行")
            row = conn.execute(
                "INSERT INTO action_writes(call_id,scope_key,turn_id,provider_id,tool_name,args_digest,status) "
                "VALUES (?,?,?,?,?,?,'unknown') ON CONFLICT DO NOTHING",
                (call_id, ctx.scope_key, ctx.turn_id, request.id or None, *key))
            if not row.rowcount:
                raise ValueError("duplicate_write")
