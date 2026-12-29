"""面向模型的记忆搜索、按引用读取与编辑工具。

职责：校验工具参数、限制返回长度，将运行时 scope 交给 MemoryRetriever。
边界：不允许模型指定其他用户 scope；修改前必须在本轮读到对应版本。
关联：Agent 注入调用身份，Memory 的公开接口检查来源权限并读取 SQLite/已登记文档。
"""
from __future__ import annotations
from agent.core.prompt.renderers import render_tool_result

import copy
from agent.types.memory.retrieval import MemoryRetrievalConfig
import re
from dataclasses import asdict

from agent.types.memory.scope import is_identity_scope
from agent.core.tools.base import Tool
from agent.types.builtin_tools import MemorySearchToolPolicy, MemoryReadToolPolicy
from agent.types.tools import ToolCallResult, ToolInvocationContext, tool_output
from agent.types.memory.scope import is_personal_scope
from .edit import MemoryEditor


class MemorySearchTool(Tool):
    name = "memory_search"
    description = (
        "按关键词检索当前用户的记忆卡片、历史对话和原始资料。"
        "已知message/tool/card/document的ID时按主键精确查找，不依赖正文关键词。"
        "返回reference与read_offset；读取命中片段时原样传给memory_read的reference/offset，不拼接文件路径。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "maxLength": 512,
                      "description": "已知的完整引用、原始ID，或要查找的具体词语或短语"},
            "mode": {"type": "string", "enum": ["keyword"], "description": "目前仅支持关键词检索"},
            "source": {"type": "string", "enum": ["all", "card", "history", "raw"],
                       "description": "all 全部；card 记忆卡片；history 对话消息；raw 工具结果与已登记 Markdown"},
            "kind": {"type": "string", "enum": ["profile", "stable_preference",
                                                  "ongoing_fact", "reusable_experience"],
                         "description": "仅搜索指定类别的卡片；对 history/raw 无效"},
            "limit": {"type": "integer", "minimum": 1, "maximum": 50},
            "offset": {"type": "integer", "minimum": 0},
            "source_message_ids": {"type": "array", "items": {"type": "string"},
                                   "minItems": 1, "maxItems": 50,
                                   "description": "可选：反查由这些原始消息提取的卡片，此时query可留空"},
        },
        "anyOf": [{"required": ["query"]}, {"required": ["source_message_ids"]}],
    }

    def __init__(self, memory) -> None:
        self.memory = memory
        self.action_contract = MemorySearchToolPolicy.action_contract
        self.config = memory.config if isinstance(getattr(memory, "config", None), MemoryRetrievalConfig) else MemoryRetrievalConfig()
        self.parameters = copy.deepcopy(self.parameters)
        props = self.parameters["properties"]
        props["query"]["maxLength"] = self.config.query_chars
        props["limit"].update(maximum=self.config.max_search_limit if self.name == "memory_search" else self.config.max_read_limit,
            default=self.config.search_limit if self.name == "memory_search" else self.config.read_limit)
        if "source_message_ids" in props:
            props["source_message_ids"]["maxItems"] = self.config.source_message_limit

    def execute(self, arguments: dict, *, context: ToolInvocationContext) -> ToolCallResult:
        scope = context.memory_scope
        if not is_identity_scope(scope):
            return ToolCallResult(ok=False, error="缺少运行时 memory scope")
        if arguments.get("mode", "keyword") != "keyword":
            return ToolCallResult(ok=False, error="当前仅支持 keyword 检索")
        query = str(arguments.get("query") or "").strip()[:self.config.query_chars]
        source_ids = arguments.get("source_message_ids")
        if not query and source_ids is None:
            return ToolCallResult(ok=False, error="query 不能为空")
        try:
            requested_limit = int(arguments.get("limit", self.config.search_limit))
            offset = int(arguments.get("offset", 0))
            hits = self.memory.search(
                scope, query, source=str(arguments.get("source") or "all"),
                kind=arguments.get("kind"), limit=requested_limit,
                offset=offset,
                **({"source_message_ids": source_ids} if source_ids is not None else {}),
            )
        except (ValueError, TypeError) as exc:
            return ToolCallResult(ok=False, error=str(exc))
        visible: list[dict] = []
        for hit in hits:
            candidate = asdict(hit)
            candidate.pop("content", None)  # 完整卡片正文只能通过 memory_read 按需读取。
            candidate["title"] = candidate["title"][:self.config.result_title_chars]
            candidate["snippet"] = candidate["snippet"][:self.config.snippet_chars]
            candidate["matched_keywords"] = tuple(value[:self.config.keyword_chars] for value in candidate["matched_keywords"][:self.config.keyword_limit])
            candidate["evidence_refs"] = tuple(value[:self.config.evidence_ref_chars] for value in candidate["evidence_refs"][:self.config.evidence_ref_limit])
            visible.append(candidate)
        has_more = len(visible) < len(hits) or len(hits) >= max(1, min(requested_limit, self.config.max_search_limit))
        data = {"mode": "keyword", "query": query, "hits": visible,
                "next_offset": max(offset, 0) + len(visible) if has_more else None}
        versions = {hit["reference"]: hit["revision"] for hit in visible
                    if hit["reference"].startswith("card:") and hit.get("revision") is not None}
        return ToolCallResult(ok=True, output=tool_output(render_tool_result(self.name, data), **data),
                              read_versions=versions)


class MemoryReadTool(Tool):
    name = "memory_read"
    description = (
        "按 memory_search 返回的引用读取记忆卡片、对话原文、工具结果或已登记 Markdown；"
        "卡片证据中的 manual:版本号 可读取历史 MEMORY.md。"
        "已知ID可直接读取，不必先搜索；原样复制引用，不把数据库ID当文件路径。"
        "长内容使用offset翻页，或用query定位正文关键词；只能读取当前用户范围内的资料。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "reference": {"type": "string", "description": "原样复制card:/message:/tool:/document:/manual:引用；唯一原始ID也可直接定位"},
            "query": {"type": "string", "maxLength": 512, "description": "可选：定位此原文中具体关键词附近的页面，避免只读取开头"},
            "offset": {"type": "integer", "minimum": 0},
            "limit": {"type": "integer", "minimum": 1, "maximum": 4000},
        },
        "required": ["reference"],
    }

    def __init__(self, memory) -> None:
        self.memory = memory
        self.action_contract = MemoryReadToolPolicy.action_contract
        self.config = memory.config if isinstance(getattr(memory, "config", None), MemoryRetrievalConfig) else MemoryRetrievalConfig()
        self.parameters = copy.deepcopy(self.parameters)
        props = self.parameters["properties"]
        props["query"]["maxLength"] = self.config.query_chars
        props["limit"].update(maximum=self.config.max_search_limit if self.name == "memory_search" else self.config.max_read_limit,
            default=self.config.search_limit if self.name == "memory_search" else self.config.read_limit)
        if "source_message_ids" in props:
            props["source_message_ids"]["maxItems"] = self.config.source_message_limit

    def execute(self, arguments: dict, *, context: ToolInvocationContext) -> ToolCallResult:
        scope = context.memory_scope
        if not is_identity_scope(scope):
            return ToolCallResult(ok=False, error="缺少运行时 memory scope")
        reference = str(arguments.get("reference") or "")
        try:
            options = {"query": str(arguments["query"])[:self.config.query_chars]} if arguments.get("query") else {}
            page = self.memory.read(scope, reference,
                                       offset=int(arguments.get("offset", 0)),
                                       limit=int(arguments.get("limit", self.config.read_limit)), **options)
        except (ValueError, TypeError) as exc:
            return ToolCallResult(ok=False, error=str(exc))
        if page is None:
            return ToolCallResult(ok=False, error="引用不存在或当前用户无权读取")
        data = asdict(page)
        if page.card_revision is None:
            data.pop("card_revision")
        if options and not re.search(re.escape(options["query"]), data["content"], re.IGNORECASE):
            return ToolCallResult(ok=False, error="当前页面没有匹配 query，请调整查询或翻页。")
        return ToolCallResult(
            ok=True, output=tool_output(render_tool_result(self.name, data), **data),
            readback_reference=page.reference,
            read_versions={page.reference: page.card_revision} if page.card_revision is not None else {},
        )


class MemoryEditTool(Tool):
    name = MemoryEditor.name
    description = MemoryEditor.description
    parameters = MemoryEditor.parameters

    def __init__(self, memory):
        from agent.types.builtin_tools import MemoryEditToolPolicy
        self.memory = memory
        self.parameters = copy.deepcopy(memory._editor.parameters)
        self.action_contract = MemoryEditToolPolicy.action_contract

    def execute(self, arguments, *, context):
        if not is_personal_scope(context.memory_scope) or not context.actor_id:
            return ToolCallResult(ok=False, error="missing_memory_scope")
        operation = arguments["operation"]
        if operation in {"card_update", "card_delete"}:
            card_id = arguments.get("card_id", "").strip().removeprefix("card:")
            revision = context.read_versions.get("card:" + card_id)
            if revision is None or revision != arguments.get("expected_revision"):
                return ToolCallResult(ok=False, error="请先在本轮搜索或读取卡片，使用返回的 revision")
        if operation in {"manual_replace", "manual_restore"}:
            version = context.read_versions.get("manual")
            if not version or version != arguments.get("expected_hash"):
                return ToolCallResult(ok=False, error="请先在本轮调用 manual_get，使用返回的 hash")
        result = self.memory.edit(arguments, context=context)
        if result.ok and operation == "manual_get":
            result.read_versions["manual"] = result.output["hash"]
        return result
