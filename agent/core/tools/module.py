"""Tools 注册工具并生成模型看到的说明。每轮执行交给 Action。"""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

from jsonschema import Draft202012Validator

from agent.core.action.permission import PermissionManager
from agent.core.action.runtime import TurnTools
from agent.types.tools import ToolProvider, ToolInvocationContext


def strict_schema(schema):
    schema = deepcopy(schema)
    def visit(node):
        if isinstance(node, dict):
            if "$ref" in node and not str(node["$ref"]).startswith("#/"):
                raise ValueError("工具 schema 禁止远程 $ref")
            if node.get("type") == "object" or "properties" in node:
                node["additionalProperties"] = False
            for value in node.values():
                visit(value)
        elif isinstance(node, list):
            for value in node:
                visit(value)
    visit(schema)
    Draft202012Validator.check_schema(schema)
    return schema


class Tools:
    def __init__(self, *, trace=None, database=None, permissions: PermissionManager | None = None):
        if trace is None:
            from agent.core.agent_loop_trace import AgentLoopTrace
            from agent.core.event_bus import EventBus
            from agent.core.perception.perception_trace import PerceptionTrace
            trace = AgentLoopTrace(EventBus(), PerceptionTrace())
        self.trace = trace
        self.permissions = permissions if permissions is not None else PermissionManager()
        self._entries = {}
        self._schemas = []
        self._database = database
        self._pool = None

    def load(self, provider: ToolProvider):
        if self._pool is not None:
            raise RuntimeError("工具已冻结，不能在装配后加载")
        for tool in provider.get_tools():
            if tool.name in self._entries:
                raise ValueError(f"重复注册工具: {tool.name}")
            contract = getattr(tool, "action_contract", None)
            if self._database is not None and contract is None:
                raise ValueError(f"工具缺少 action 定级: {tool.name}")
            if contract and contract.output_schema is not None:
                Draft202012Validator.check_schema(contract.output_schema)
            description = tool.description
            if contract:
                policy = contract.policy
                description += f"\n何时使用：{policy.when_to_use}\n何时不用：{policy.when_not_to_use}"
            self._schemas.append({"type": "function", "function": {"name": tool.name,
                "description": description, "parameters": strict_schema(tool.parameters)}})
            self._entries[tool.name] = tool

    def prepare(self):
        if self._pool is None:
            self._pool = ThreadPoolExecutor(thread_name_prefix="action")

    def stop(self):
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None

    def bind(self, invocation: ToolInvocationContext, *, toolset="default"):
        if self._pool is None:
            raise RuntimeError("工具尚未装配")
        if toolset not in ("default", "notify"):
            raise ValueError(f"未知工具集: {toolset}")
        entries = self._entries if toolset == "default" else {}
        return TurnTools(entries, invocation, trace=self.trace, database=self._database,
                         pool=self._pool, schemas=self._schemas if entries else [], permissions=self.permissions)

    def get(self, name):
        return self._entries.get(name)

    def list_tools(self):
        return list(self._entries)

    def names(self):
        return tuple(self._entries)

    def get_tools(self):
        return tuple(self._entries.values())

    def get_schemas(self):
        return deepcopy(self._schemas)
