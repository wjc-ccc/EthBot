"""应用装配与生命周期。模型、渠道、网关、技能、工具和存储都在 core 内装配。"""
from __future__ import annotations

from functools import partial
from pathlib import Path

from agent.core.action.permission import PermissionManager
from agent.core.agent import Agent
from agent.core.agent_loop_trace import AgentLoopTrace
from agent.core.channel.channel_frontier import FrontierChannel
from agent.core.channel.registry import autostart_channels
from agent.core.cron.jobs import JobStore
from agent.core.cron.scheduler import CronScheduler
from agent.core.event_bus import EventBus
from agent.core.environment_snapshot import EnvironmentSnapshotter
from agent.core.gateway.gateway import Gateway
from agent.core.gateway.message_bus import MessageBus
from agent.core.mail.account import poll_new_mail
from agent.core.mail.tools import MailTools
from agent.core.memory.memory import Memory
from agent.core.model.registry import ModelRegistry
from agent.core.model.request_context import RequestContextRecorder
from agent.core.perception.perception_anchor import ModelAnchorBuilder
from agent.core.perception.perception_engine import PerceptionBuilder
from agent.core.perception.perception_trace import PerceptionTrace
from agent.core.skills.registry import SkillRegistry
from agent.core.skills.repository import SkillRepository
from agent.core.storage.sqlite.runtime_storage import RuntimeStorage
from agent.core.tools.local import LocalTools
from agent.core.tools.local_support import stop_background
from agent.core.tools.module import Tools
from agent.types.gateway import GatewayConfig
from agent.types.perception.engine import PerceptionConfig
from agent.types.prompt import PromptConfig
from agent.types.runtime import RuntimeConfig


### 负责所有后台进程 或者 线程的启动 （memory reviewer or gateway or cron 管理 or 邮件监督）
class AgentRuntime:
    def __init__(self, *, config, gateway, agent, models, tools, skills, storage,
                 memory, events, perception_trace, scheduler):
        self.config, self.gateway, self.agent = config, gateway, agent
        self.models, self.tools, self.skills = models, tools, skills
        self.storage, self.memory = storage, memory
        self.events, self.perception_trace = events, perception_trace
        self.scheduler = scheduler
        self._started = self._stopped = False

    def start(self):
        if self._started:
            return
        if self._stopped:
            raise RuntimeError("已停止的 Runtime 不能重新启动")
        self.gateway.start()
        if self.memory is not None:
            self.memory.start()
        autostart_channels(self.gateway)
        for name in ("frontier", "cli"):
            channel = self.gateway.get_channel(name)
            if channel is not None:
                channel.start()
        self.scheduler.start()
        self._started = True

    def stop(self):
        if self._stopped:
            return
        self.scheduler.stop()
        self.gateway.stop()
        if self.memory is not None:
            self.memory.stop()
        stop_background()
        self.tools.stop()
        self.storage.db.close()
        self._started, self._stopped = False, True

    def describe(self):
        return self.agent.describe()


def build_runtime(config: RuntimeConfig | None = None, *, model_registry=None) -> AgentRuntime:
    """从数据目录开始组装一套独立的运行环境，后台线程由 start 统一启动。"""
    from agent.core.provider import ROOT

    config = config or RuntimeConfig()
    data_root = Path(config.data_root) if config.data_root is not None else ROOT / "data"
    models = model_registry if model_registry is not None else ModelRegistry.default()
    trace = AgentLoopTrace(EventBus(), PerceptionTrace())
    storage = RuntimeStorage.open(data_root / "agent.db")

    # ---- 技能 + 工具（目录注册；版本库只备份，不参与启动）----
    skills_root = data_root / "skills"
    skills_root.mkdir(parents=True, exist_ok=True)
    skills = SkillRegistry(skill_dirs=[skills_root])
    SkillRepository(skills_root, db=storage.db).record(skills.loaded())
    jobs = JobStore(data_root / "users")
    bus = MessageBus(maxsize=(config.gateway_config or GatewayConfig()).queue_size)
    permissions = PermissionManager(
        config.permissions,
        workspace_root=ROOT,
        data_root=data_root,
    )
    tools = Tools(trace=trace, database=storage.db, permissions=permissions)
    tools.load(LocalTools())
    tools.load(skills)
    tools.load(jobs)
    tools.load(MailTools(jobs, notify=bus.publish_outbound))

    ### 启动memory模块
    if config.use_memory:
        memory = Memory(
            storage,
            models,
            root=data_root / "memory",
            project_root=ROOT,
            event_bus=trace.events,
        )
        tools.load(memory)
    else:
        memory = None

    ### 启动tools模块
    tools.prepare()
    # 先确定可用工具，再决定模型能看到的上下文和工具说明。
    model = models.get()
    perception = _build_perception(model, trace, tools, config.system_prompt_path)
    agent = Agent(
        model, perception=perception, tools=tools, skills=skills, trace=trace,
        store=storage.sessions, memory=memory,
        environment=EnvironmentSnapshotter(storage.executions) if memory is not None else None,
        request_contexts=RequestContextRecorder(storage.request_contexts),
        media_config=config.channel_config.media if config.channel_config is not None else None,
    )
    gateway = Gateway(agent=agent, config=config.gateway_config, workers=config.workers,
                      event_bus=trace.events, bus=bus)
    gateway.channel_config = config.channel_config
    gateway.register_channel(FrontierChannel({"policy": config.channel_config}))
    return AgentRuntime(
        config=config, gateway=gateway, agent=agent, models=models, tools=tools, skills=skills,
        storage=storage, memory=memory, events=trace.events, perception_trace=trace.perception,
        scheduler=CronScheduler(gateway, jobs, fetch_mail=partial(poll_new_mail)),
    )


def _build_perception(model, trace: AgentLoopTrace, tools: Tools, system_prompt_path: Path | None) -> PerceptionBuilder:
    from agent.core.provider import build_admission_policy, build_context_judge

    perception_config = PerceptionConfig()
    admission = build_admission_policy().model_copy(update={"readback": tools.get("memory_read") is not None})
    prompts = PromptConfig()
    if system_prompt_path is not None:
        from dataclasses import replace
        prompts = replace(prompts, system_prompt=Path(system_prompt_path).read_text(encoding="utf-8"))
    return PerceptionBuilder(
        trace=trace.perception, events=trace.events,
        anchor_builder=ModelAnchorBuilder(model, config=perception_config.anchor_config, prompt_config=prompts),
        context_judge=build_context_judge(min_kind_probability=admission.min_kind_probability),
        admission_policy=admission, config=perception_config, prompt_config=prompts,
    )
