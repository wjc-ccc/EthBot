"""
后端装配与启动逻辑

build_runtime() 装配 AgentRuntime，模块职责见 agent/core/runtime.py：
    ModelRegistry（provider 访问入口）
    Tools（本地工具、技能、定时任务、邮件和记忆）
    SkillRegistry（扫描 data/skills）
    Agent（一轮的准备、执行和提交）
    Gateway + MessageBus（消息运输和同会话排队；可选 Memory）

main() 提供两种运行模式：
    python main.py            → HTTP 模式：frontier 前端的后端（默认 :8000）
    python main.py --cli      → 终端对话模式

记忆开关：
    --use-memory / --no-use-memory（默认开启）
    控制记忆快照、工具与后台提炼；会话始终保存到 SQLite。
只读观察：
    --enable-memory-debug / --no-enable-memory-debug（默认开启）
"""
from __future__ import annotations

import sys

# 直接执行本文件时，解释器把 agent/ 放在 sys.path[0]，
# agent/types 会挡住标准库 types。先改回仓库根目录再导入。
if __name__ == "__main__" and __package__ in {None, ""}:
    _file = __file__.replace("\\", "/")
    _agent_dir = _file.rsplit("/", 1)[0]
    _root = _agent_dir.rsplit("/", 1)[0]

    def _norm(path: str) -> str:
        return path.replace("\\", "/").rstrip("/").lower()

    if sys.path and _norm(sys.path[0]) == _norm(_agent_dir):
        sys.path[0] = _root
    elif all(_norm(item) != _norm(_root) for item in sys.path if item):
        sys.path.insert(0, _root)
    __package__ = "agent"

import json
from dataclasses import replace
import argparse
import logging
from pathlib import Path

from .core.channel.channel_cli import CliChannel
from .core.channel.registry import autostart_channels
from agent.core.gateway.http_api import FrontierHttpServer
from agent.core.runtime import AgentRuntime, build_runtime
from agent.core.storage.sqlite.notes_store import NotesStore
from agent.types.action.permission import PERMISSION_MODES, PermissionConfig
from agent.types.runtime import RuntimeConfig

logger = logging.getLogger(__name__)


def _print_runtime_banner(runtime: AgentRuntime) -> None:
    description = runtime.describe()
    print(f"[runtime] model={description.model} memory={description.memory} storage={description.storage}")
    print(f"[runtime] tools={', '.join(description.tools)}")
    if getattr(runtime, "tools", None) is not None:
        print(f"[action] permission_mode={runtime.tools.permissions.mode}")
    if description.database is not None:
        print(f"[storage] SQLite 数据库: {description.database}")
    if description.memory:
        from agent.types.memory.context_loader import MemoryContextConfig
        from agent.types.memory.review_scheduler import MemoryScheduleConfig
        from agent.types.memory.markdown_documents import MemoryDocumentConfig
        context = MemoryContextConfig()
        schedule = MemoryScheduleConfig()
        document = MemoryDocumentConfig()
        print(f"[memory] Markdown 分册目录: {Path(description.database).parent / context.directory}")
        print(f"[memory] Reviewer: 单会话预热提取（最高每{schedule.batch_turns}轮），单会话空闲{schedule.idle_seconds:g}秒刷新；reflection空闲{schedule.reflection_idle_seconds:g}秒执行")
        print(f"[memory] {document.manual_filename} 按文档加载；全局稳定偏好常驻上限 {context.pinned_preference_limit} 张/{context.pinned_preference_max_chars} 字；四类卡片按需召回 {context.experience_limit} 张；其余内容按工具检索")
    else:
        print("[memory] 已关闭")


def _run_http(runtime: AgentRuntime, *, port: int, enable_memory_debug: bool) -> None:
    """HTTP 模式：Gateway + FrontierHttpServer，供 frontier 前端调用。"""
    from .core.provider import AGENT_HTTP_ALLOWED_ORIGINS, AGENT_HTTP_TOKEN

    gateway = runtime.gateway
    runtime.start()
    notes_store = NotesStore(runtime.storage.db.path.parent / "notes.db")
    server = None
    try:
        server = FrontierHttpServer(
            gateway, port=port, enable_memory_debug=enable_memory_debug,
            observe_databases={"agent": runtime.storage.db.path},
            api_token=AGENT_HTTP_TOKEN,
            allowed_origins=AGENT_HTTP_ALLOWED_ORIGINS, storage=runtime.storage, notes_store=notes_store,
            perception_trace=runtime.perception_trace,
            memory=runtime.memory, request_contexts=runtime.agent.request_contexts,
        )
        print(f"[backend] HTTP API 已启动: http://127.0.0.1:{port}")
        print(f"[board] 任务看板库: {notes_store.path}")
        if AGENT_HTTP_TOKEN is None:
            print("[backend] 未配置 AGENT_HTTP_TOKEN：仅限本机访问，浏览器 Origin 白名单仍生效")
        print("[backend] 前端开发: cd frontier && npm run dev")
        if enable_memory_debug:
            print("[backend] Memory Debug API 已开启（/api/debug/memory/*）")
        _print_runtime_banner(runtime)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if server is not None:
            server.server_close()
        notes_store.close()
        runtime.stop()
        print("[backend] 已停止")


def _run_cli(runtime: AgentRuntime) -> None:
    """终端模式：注册 CliChannel，同步一问一答。"""
    # 管道输入（echo ... | python main.py --cli）按 UTF-8 解码；
    # 交互式终端保持系统编码不动（Windows 中文控制台是 GBK）
    import sys
    if not sys.stdin.isatty():
        sys.stdin.reconfigure(encoding="utf-8", errors="replace")
    if not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    gateway = runtime.gateway
    # CliChannel 的出站投递不打印：CLI 模式用 ask() 的同步返回值自己打印
    cli = CliChannel()
    gateway.register_channel(cli)
    runtime.start()
    print("[cli] 已进入对话模式，/new 重开会话，Ctrl+C 退出")
    _print_runtime_banner(runtime)
    try:
        while True:
            try:
                text = input("you > ").strip()
            except EOFError:
                break
            if not text:
                continue
            reply = gateway.ask(cli.parse_to_InboundEvent(text))
            error = (reply.metadata or {}).get("error")
            persistence = (reply.metadata or {}).get("persistence_error")
            if error:
                print(f"ai  > [error] {error}")
            else:
                print(f"ai  > {reply.text}")
            if persistence:
                print(f"[storage] persistence_error: {persistence}")
    except KeyboardInterrupt:
        pass
    finally:
        runtime.stop()
        print("\n[cli] 已退出")


def _parse_args() -> tuple[argparse.Namespace, RuntimeConfig]:
    """显式命令行开关优先，其次读配置文件，未指定的值用 RuntimeConfig 默认值。"""
    parser = argparse.ArgumentParser(description="EthBot 后端")
    parser.add_argument("--config", type=Path, help="RuntimeConfig JSON 文件；密钥仍从 env 加载")
    parser.add_argument("--cli", action="store_true", help="终端对话模式（默认 HTTP 模式）")
    parser.add_argument("--port", type=int, default=8000, help="HTTP 模式监听端口")
    parser.add_argument(
        "--permission-mode",
        choices=PERMISSION_MODES,
        default=None,
        help="权限模式（default / acceptEdits / plan / dontAsk / bypassPermissions），覆盖默认权限配置",
    )
    parser.add_argument(
        "--use-memory",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="启用记忆快照、工具与后台提炼（默认开；用 --no-use-memory 关闭；会话始终保存到 SQLite）",
    )
    parser.add_argument(
        "--enable-memory-debug",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="开启只读 Memory Debug HTTP（/api/debug/memory/*；默认开；用 --no-enable-memory-debug 关闭）",
    )
    args = parser.parse_args()
    config = RuntimeConfig()
    if args.config is not None:
        try:
            config = RuntimeConfig.from_dict(json.loads(args.config.read_text(encoding="utf-8-sig")))
        except (OSError, ValueError, TypeError) as exc:
            parser.error(f"无法加载 runtime config: {exc}")
    permissions = config.permissions
    if args.permission_mode is not None:
        permissions = (permissions or PermissionConfig()).model_copy(
            update={"default_mode": args.permission_mode}
        )
    return args, replace(
        config,
        use_memory=config.use_memory if args.use_memory is None else args.use_memory,
        permissions=permissions,
    )


def main() -> None:
    # 日志必须在最早配置（config.yml: LOG_PATH / LOG_LEVEL）
    from logging.loggingTool import setup_logging
    setup_logging()

    args, config = _parse_args()
    runtime = build_runtime(config)
    if args.cli:
        _run_cli(runtime)
    else:
        _run_http(runtime, port=args.port, enable_memory_debug=args.enable_memory_debug)


if __name__ == "__main__":
    main()
