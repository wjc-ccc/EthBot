"""Agent 对网关公开的执行协议，不包含运输和内部阶段状态。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from agent.types.channel import InboundEvent, SessionSource
from agent.types.conversation import SessionReset, TurnResult


@dataclass(frozen=True)
class AgentStatus:
    agent_id: str = "main"
    sessions: tuple[dict, ...] = ()
    memory: bool = False
    storage: str = "sqlite"
    database: str | None = None
    model: str = "unknown"
    tools: tuple[str, ...] = ()
    skills: tuple[str, ...] = ()


class AgentProtocol(Protocol):
    agent_id: str

    def run_turn(self, session_key: str, event: InboundEvent) -> TurnResult: ...

    def reset_session(self, session_key: str, source: SessionSource) -> SessionReset: ...

    def describe(self) -> AgentStatus: ...
