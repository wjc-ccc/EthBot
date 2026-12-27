"""Agent：会话轮次、模型迭代、事实提交。"""
from __future__ import annotations

import logging
import os
import time
import uuid
from dataclasses import dataclass

from agent.core.building_messages import build_assistant_message, build_tool_message, build_user_message
from agent.core.memory.memory_scope import build_memory_scope
from agent.core.memory.memory_trace import MemoryTurnTrace
from agent.core.model.media_messages import prepare_model_messages
from agent.core.model.request_context import RequestContextRecorder, model_session
from agent.core.perception.errors import AnchorCompactionError
from agent.core.action.runtime import TurnTools
from agent.types.agent import AgentStatus
from agent.types.agent_loop import LoopConfig
from agent.types.channel import InboundEvent, SessionSource
from agent.types.conversation import Message, Session, SessionReset, TurnResult
from agent.types.memory.scope import IdentityScope
from agent.types.memory.snapshot import MemorySnapshot
from agent.types.memory.source import TurnRecord
from agent.types.model import ModelResponse
from agent.types.model_usage import normalized_usage
from agent.types.perception.result import PerceptionResult
from agent.types.skills import SkillSnapshot
from agent.types.tools import ToolInvocationContext

logger = logging.getLogger(__name__)

### 轮次内信息统计
@dataclass
class _TurnState:
    """一轮私有状态。只在 Agent 内传递，不进入 Gateway 或其他模块。"""

    session: Session
    scope: IdentityScope
    session_key: str
    user_message: Message
    started: int
    memory_trace: MemoryTurnTrace
    memory_snapshot: MemorySnapshot | None = None
    skill_snapshot: SkillSnapshot | None = None
    turn_tools: TurnTools | None = None
    invocation: ToolInvocationContext | None = None

    @property
    def turn_id(self) -> str:
        return self.user_message.turn_id

    def failure(self, error: str, *, text: str | None = None) -> TurnResult:
        return TurnResult(session_id=self.session.session_id, turn_id=self.turn_id,
                          completed=False, error=error, final_text=text or error)

    def record_response(self, response: ModelResponse, iteration: int) -> None:
        """工具请求、最终答案、截断文本都先记成一条助手消息。"""
        message = build_assistant_message(response.text, response.tool_calls)
        message.turn_id = self.turn_id
        message.iteration = iteration
        message.finish_reason = response.finish_reason
        if response.finish_reason == "length":
            message.status = "failed"
        self.session.last_input_tokens = normalized_usage(response.usage or {})[0]
        self.session.add_message(message)


class Agent:
    """完整执行一轮；消息运输和同会话排队仍由 Gateway 管理。"""

    def __init__(self, model, *, perception, tools, skills, trace, store,
                 memory=None, environment=None, config=None,
                 request_contexts=None, media_config=None):
        self.model = model
        self.perception = perception
        self.tools = tools
        self.skills = skills
        self.trace = trace
        self.store = store
        self.memory = memory
        self.environment = environment
        self.config = config or LoopConfig()
        self.agent_id = self.config.agent_id
        self.media_config = media_config
        self.request_contexts = request_contexts if request_contexts is not None else RequestContextRecorder()

    def run_turn(self, session_key: str, event: InboundEvent) -> TurnResult:
        """冻结本轮输入、执行模型与工具，并在返回前提交完整事实。"""
        state = self._prepare_turn(session_key, event)
        try:
            result = self._execute_turn(state, event)
            self._commit_turn(state, result)
            return result
        finally:
            if self.memory is not None:
                self.memory.activity(state.scope, running=False, session_id=state.session.session_id)

    def _execute_turn(self, state: _TurnState, event: InboundEvent) -> TurnResult:
        """准备或执行异常也要生成结果，让本轮走同一条保存路径。"""
        try:
            with model_session(state.session.session_id), state.memory_trace.activate():
                self._freeze_inputs(state, event)
                return self._iterate(state, iteration_limit=self.config.max_iterations,
                                     ephemeral_prompt=event.ephemeral_prompt)
        except Exception as exc:
            logger.exception("turn 执行失败 key=%s", state.session_key)
            if all(message.message_id != state.user_message.message_id for message in state.session.messages):
                state.session.add_message(state.user_message)
            return state.failure(str(exc), text="处理失败，请稍后重试。")

    def _prepare_turn(self, session_key, event) -> _TurnState:
        """加载当前会话并创建本轮用户消息。"""

        ### 首先鉴权 ＋ 构建session
        session, scope = self._session_for(session_key, event.source)
        user_message = build_user_message(event)

        user_message.turn_id = uuid.uuid4().hex[:12]
        started = int(time.time() * 1000)
        memory_trace = MemoryTurnTrace(scope_key=scope.storage_key, session_id=session.session_id,
                                      started_at=started)
        memory_trace.bind(user_message.turn_id, user_message)
        if self.memory is not None:
            self.memory.activity(scope, running=True, session_id=session.session_id)
        return _TurnState(session=session, scope=scope, session_key=session_key, user_message=user_message,
                          started=started, memory_trace=memory_trace)

    def _freeze_inputs(self, state: _TurnState, event: InboundEvent) -> None:
        """冻结记忆、技能和工具，并把本轮用户消息写入会话。"""
        state.memory_snapshot = self.memory.freeze(
            state.scope, session_id=state.session.session_id, query=event.text or "",
        ) if self.memory is not None else None
        state.session.add_message(state.user_message)
        experience = state.memory_snapshot.render_experience() if state.memory_snapshot is not None else None
        ### 记忆自动召回 设定类别system_injected（作为message信息传入）
        if experience:
            state.session.add_message(Message(role="user", source_type="system_injected",content_text=experience, turn_id=state.turn_id))
        ### 记录轮次开始
        self.trace.emit("turn_start", state.turn_id, state.session, state.session_key,
                        user_text=state.user_message.content_text[:self.config.preview_chars],
                        message_count=state.session.message_count)
        logger.info("turn 开始 turn_id=%s session=%s", state.turn_id, state.session.session_id)

        state.skill_snapshot = self._freeze_skills(memory_scope=state.scope)
        ### ？ 这个字段何意味
        # 工具靠这份信息识别调用者、所属会话和可用技能，多次迭代共用它。
        state.invocation = ToolInvocationContext(
            session_id=state.session.session_id, session_key=state.session_key, turn_id=state.turn_id,
            source_message_id=state.user_message.message_id, memory_scope=state.scope, skills=state.skill_snapshot,
            agent_id=self.agent_id, actor_id=event.source.user_id or "", role="user", channel=state.session.channel,
        )
        state.turn_tools = self.tools.bind(state.invocation, toolset=event.metadata.get("toolset", "default"))

    def _freeze_skills(self, *, memory_scope):
        """本 turn 只冻结一次技能，后续迭代与 use_skill 都看这份快照。"""
        if self.skills is None:
            return None
        user_id = getattr(memory_scope, "user_id", None)
        return self.skills.freeze(user_id=user_id)

    def _iterate(self, state: _TurnState, *, ephemeral_prompt, iteration_limit) -> TurnResult:
        """每次迭代都重新组装上下文。只有工具结果需要再交给模型。"""
        session = state.session
        turn_id = state.turn_id
        for iteration in range(1, iteration_limit + 1):
            # 唯一上下文主链：Perception 内部固定执行加载 → 分级 → 构建。
            try:
                context = self.perception.build(
                    session, snapshots=(state.memory_snapshot, state.skill_snapshot, state.turn_tools.snapshot),
                    ephemeral_prompt=ephemeral_prompt, trace_id=turn_id, iteration=iteration,
                )
            except AnchorCompactionError as exc:
                self.trace.perception.record_failure(turn_id, iteration, "anchor_compaction_failed")
                logger.warning("turn Anchor 压缩失败 turn_id=%s code=%s detail=%s", turn_id, exc.code, exc.detail)
                self.trace.emit("turn_error", turn_id, session, state.session_key,
                                error="anchor_compaction_failed", anchor_error_code=exc.code)
                return state.failure("anchor_compaction_failed")
            except Exception:
                self.trace.perception.record_failure(turn_id, iteration, "context_build_failed")
                raise

            self.trace.emit("llm_request", turn_id, session, state.session_key,
                            iteration=iteration, **context.metrics.event_data())
            try:
                ## TODO：针对于不同的错误信息应该使用不同的 retry方法
                response = self._ask_model(state, context, iteration)
            except Exception as exc:
                session.last_input_tokens = None
                logger.exception("模型调用最终失败 turn_id=%s", turn_id)
                self.trace.emit("turn_error", turn_id, session, state.session_key, error=str(exc))
                return state.failure(f"模型调用失败: {exc}")

            self.trace.model_response(turn_id, session, state.session_key, iteration, response,
                                      preview_chars=self.config.preview_chars)
            state.record_response(response, iteration)
            if response.finish_reason == "length":
                # 截断载荷保留为失败事实，不执行未生成完的工具批次，也不伪装成终答。
                self.trace.emit("turn_error", turn_id, session, state.session_key, error="model_output_truncated")
                return state.failure("model_output_truncated")

            ## 判断是否工具调用
            if response.has_tool_calls:
                # 工具模块返回执行事实，Agent 统一记录和回注。
                for record in state.turn_tools.execute(response.tool_calls):
                    session.tool_calls.append(record)
                    session.add_message(build_tool_message(record, config=self.perception.config))
                continue

            ## 记录当前结果messages
            ## 不需要 这里使用jev来判断对应的工具回复了 不需要定死类别
            self.trace.emit("turn_end", turn_id, session, state.session_key,
                            final_text=response.text[:self.config.preview_chars], iterations=iteration)
            logger.info("turn 完成 turn_id=%s 迭代=%d", turn_id, iteration)
            return TurnResult(final_text=response.text, session_id=session.session_id, turn_id=turn_id)

        fallback = "（抱歉，这个问题需要的推理步骤超出了我的上限，请换个问法或拆小一点再试。）"
        logger.warning("turn 超过最大迭代 turn_id=%s max=%d", turn_id, iteration_limit)
        fallback_message = build_assistant_message(fallback)
        fallback_message.turn_id = turn_id
        fallback_message.iteration = iteration_limit
        session.add_message(fallback_message)
        self.trace.emit("turn_error", turn_id, session, state.session_key, error="max_iterations")
        return state.failure("max_iterations")

    def _ask_model(self, state: _TurnState, context: PerceptionResult, iteration: int) -> ModelResponse:
        response = self._chat_with_retry(state, context, iteration)
        if self.memory is not None:
            self.memory.record_exposure(
                state.invocation, state.session, state.memory_snapshot, context,
                iteration=iteration, model=self.model,
            )
        return response

    ## retry适合网络波动  对于有error的 一部分是阻止二次尝试 + 工具出错的熔断工具并返回工具错误信息 + 参数错误的传出工具提示的错误信息
    def _chat_with_retry(self, state: _TurnState, context: PerceptionResult, iteration: int) -> ModelResponse:
        """同一次迭代的重试共用输入，每次尝试各自记录请求和用量。"""
        messages = prepare_model_messages(
            context.messages, supports_images=bool(getattr(self.model, "supports_images", False)), config=self.media_config
        )
        # 通知轮次没有可用工具。
        tools = list(context.tool_schemas) or None
        options = {"max_tokens": context.output_token_limit} if context.output_token_limit is not None else {}
        attempts = self.config.model_retries + 1
        for attempt in range(1, attempts + 1):
            started = time.time()
            response = error = memory_request_id = None
            try:
                memory_request_id = state.memory_trace.request(
                    messages, iteration=iteration, attempt=attempt, snapshot=state.memory_snapshot,
                    session=state.session, included_message_ids=context.included_message_ids,
                )
                ## 记录对应的传入上下文
                ### TODO：这里也应该把传入的文件一起传入
                with self.request_contexts.capture(
                    turn_id=state.turn_id, iteration=iteration, attempt=attempt,
                    provider=getattr(self.model, "name", None), model=getattr(self.model, "model_name", None),
                    messages=messages, tools=tools, options=options,
                ):
                    ## 调用LLM生成回复和检验
                    response = self.model.chat(messages, tools=tools, **options)
                    if not (response.text or "").strip() and not response.tool_calls and response.finish_reason != "length":
                        raise RuntimeError("empty_model_response")
                return response
            except Exception as exc:
                error = str(exc)
                logger.warning("模型调用失败（第 %d/%d 次）: %s", attempt, attempts, exc)
                if attempt == attempts:
                    raise
            finally:
                finished = time.time()
                if memory_request_id is not None:
                    state.memory_trace.request_finished(memory_request_id, error=error)
                self.trace.record_model_call(
                    state.turn_id, iteration, attempt=attempt, model=self.model,
                    started=started, finished=finished, response=response, error=error,
                )
            time.sleep(self.config.retry_backoff_seconds * attempt)

    def _commit_turn(self, state: _TurnState, result: TurnResult) -> None:
        """保存事实。会话事实和暂存的记忆卡片在同一事务提交。"""
        if not result.completed:
            self._mark_failed_turn_messages(state.session, state.user_message)
            self._append_error(state.session, result.final_text, result.turn_id)
        perception_turn = self.trace.perception.get(result.turn_id)
        status = "interrupted" if result.interrupted else "completed" if result.completed else "failed"
        turn = TurnRecord(
            turn_id=result.turn_id, session_id=state.session.session_id, status=status,
            user_message_id=state.user_message.message_id, started_at=state.started,
            finished_at=int(time.time() * 1000), error_text=result.error,
            memory_run=state.memory_trace.finish(
                status="succeeded" if result.completed else "interrupted" if result.interrupted else "failed",
                error=result.error),
            input_token_count=perception_turn.input_token_count if perception_turn is not None else None,
            output_token_count=perception_turn.output_token_count if perception_turn is not None else None,
        )
        try:
            self.store.commit_turn(state.session, turn, scope=state.scope, perception=perception_turn)
        except Exception as exc:
            logger.exception("commit_turn 失败 turn_id=%s", result.turn_id)
            result.persistence_error = str(exc)
            if any(call.turn_id == result.turn_id and call.pending_mutation is not None for call in state.session.tool_calls):
                result.error = "memory_write_failed"
                result.final_text = "记忆写入失败，本轮修改未保存。请重试。"
        else:
            self.trace.perception.finish(result.turn_id)
            self._after_commit(turn, state.skill_snapshot, state.turn_tools)

    def _after_commit(self, turn, skill_snapshot, turn_tools):
        if self.memory is not None:
            try:
                self.memory.after_commit(turn)
            except Exception:
                logger.exception("Memory reviewer notify 失败 turn_id=%s", turn.turn_id)
        if self.environment is not None:
            try:
                self.environment.capture(
                    session_id=turn.session_id, turn_id=turn.turn_id, cwd=os.getcwd(),
                    model_name=getattr(self.model, "model_name", None),
                    system_prompt_text=self.perception.prompts.system_prompt,
                    tool_schemas=list(turn_tools.snapshot.schemas) if turn_tools is not None else [],
                    skill_versions={ref.name: ref.content_hash for ref in skill_snapshot.selected} if skill_snapshot is not None else {},
                )
            except Exception:
                logger.exception("env snapshot 失败 turn_id=%s", turn.turn_id)

    @staticmethod
    def _append_error(session: Session, text: str, turn_id: str) -> Message:
        message = build_assistant_message(text)
        message.status = "failed"
        message.source_type = "gateway_generated"
        message.turn_id = turn_id
        return session.add_message(message)

    @staticmethod
    def _mark_failed_turn_messages(session: Session, user_msg: Message) -> None:
        for message in session.messages:
            if message.seq_id > user_msg.seq_id:
                message.status = "failed"
                message.source_type = "failed_turn_partial"

    def reset_session(self, session_key: str, source: SessionSource) -> SessionReset:
        session, scope = self._session_for(session_key, source)
        reset = self.store.close_and_reset(session_key, session, scope=scope,
                                           channel=source.channel, author_id=source.user_id or "")
        # 事务 commit 成功后才对 closed_session 触发 session_end hook
        if self.memory is not None:
            self.memory.on_session_end(reset.closed_session)
        return reset

    def describe(self) -> AgentStatus:
        return AgentStatus(
            agent_id=self.agent_id, sessions=tuple(self.store.list_sessions()),
            memory=self.memory is not None,
            storage="sqlite", database=str(self.store.db.path),
            model=getattr(self.model, "name", "unknown"),
            tools=tuple(self.tools.list_tools()),
            skills=tuple(self.skills.list_skills()) if self.skills is not None else (),
        )

    def _session_for(self, session_key, source):
        scope = build_memory_scope(source)
        session = self.store.get_or_create(session_key, scope=scope, channel=source.channel,author_id=source.user_id or "")
        return session, scope
