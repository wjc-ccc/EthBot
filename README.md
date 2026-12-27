# EthBot · 从一次提问读懂代码

这是一个能聊天、调用工具、记住经验的个人助手。网页、终端和消息平台都能把问题交给同一个 Agent。

**第一次看代码，先打开 [agent.py](agent/core/agent.py)，搜索 `run_turn`。** 这里负责从收到一句话到交回答案的全过程。想知道程序怎么启动，再看 [build_runtime](agent/core/runtime.py)。

```mermaid
flowchart TD
    A["网页、终端、飞书、微信、QQ"] --> B["InboundEvent → MessageBus"]
    C["定时任务、邮件通知"] --> B
    B --> D["Gateway 按 session_key 排队"]
    D --> E["Gateway 处理 /help、/new、/reset"]
    E -->|普通请求| F["Agent.run_turn 加载历史，固定本轮记忆、技能和工具"]
    F --> G["Perception 组装模型输入"]
    G --> H{"主模型返回什么？"}
    H -->|工具请求| I["Action 校验并执行，记录结果或拒绝原因"]
    I -->|追加工具消息| G
    H -->|最终回答| J["提交本轮记录到 SQLite"]
    J --> K["Gateway 经 MessageBus 回送原渠道"]
    J -.->|满足记忆处理条件| L["后台提炼、审核经验"]
    L -.->|后续对话召回| F
```

[SessionQueue](agent/core/gateway/session_queue.py) 让同一会话的消息依次执行，不同会话可以并行。[CronScheduler](agent/core/cron/scheduler.py) 为定时任务和邮件通知创建独立线程标识，交给同一个网关。邮件通知使用空工具集。

## 跟着一道算术题走一遍

在网页输入「算一下 (3+5)×2」。假设模型选择调用计算器，按下面的顺序读就能跟完这一轮。

| 步骤 | 发生了什么 | 从哪里看 |
| --- | --- | --- |
| 1. 发送 | 聊天页显示你的问题，向后端发送 `POST /api/chat`。 | [submitUserText](frontier/src/stores/chat.ts) → [sendChat](frontier/src/api/chat.ts) |
| 2. 排队 | 后端把网页请求转成统一消息。`ask` 等待回复，同一会话的下一条消息先排队。 | [_handle_chat](agent/core/gateway/http_api.py) → [Gateway.ask](agent/core/gateway/gateway.py) → [SessionQueue.submit](agent/core/gateway/session_queue.py) |
| 3. 准备 | 取出历史，加上用户问题，固定本轮能用的记忆、技能和工具。 | [Agent.run_turn](agent/core/agent.py) 里的 `_prepare_turn`、`_freeze_inputs` |
| 4. 第一次问模型 | 把需要的内容组装好。模型返回工具名 `calculator` 和参数 `(3+5)*2`。 | [PerceptionBuilder.build](agent/core/perception/perception_engine.py) → [Agent._ask_model](agent/core/agent.py) |
| 5. 计算 | Python 算出 16。Agent 把计算结果作为一条 `tool` 消息加入会话。 | [TurnTools.execute](agent/core/action/runtime.py) → [CalculatorTool.execute](agent/core/tools/calculator_tools.py) → [build_tool_message](agent/core/building_messages.py) |
| 6. 第二次问模型 | `_iterate` 重新组装输入，模型这次看到了 16，给出最终回答。 | [Agent._iterate](agent/core/agent.py) 里工具分支末尾的 `continue` |
| 7. 保存并回复 | 将本轮消息、工具记录等一起提交。网关把回答送回等待中的网页请求。 | [Agent._commit_turn](agent/core/agent.py) → [SqliteSessionStore.commit_turn](agent/core/storage/sqlite/session_store.py) → [Gateway._outbound_dispatch_loop](agent/core/gateway/gateway.py) |

**问一次，为什么模型会收到两次请求？** 第一次让它决定用什么工具，第二次让它根据工具结果作答。两次请求共用一个 `turn_id`。在这个例子中，最简消息顺序是 `user → assistant → tool → assistant`。

| 代码里的词 | 可以怎么理解 | 什么时候变 |
| --- | --- | --- |
| `session_key` | 消息应该排到哪一队 | 换渠道、聊天对象或线程等会改变它，生成规则见 [session_key.py](agent/core/gateway/session_key.py) |
| `session_id` | 当前这段聊天的编号 | 输入 `/new` 后换新编号，原队列和旧记录保留 |
| `turn_id` | 这一轮问答的编号 | 下一条普通提问开始新的一轮 |
| `iteration` | 这一轮里第几次组装输入问模型 | 工具返回结果后进入下一次迭代 |
| `attempt` | 同一份输入第几次尝试发送 | 模型请求失败后重试会递增，下一次迭代从 1 开始 |

### 每次推理会重新准备哪些内容？

同一轮复用已选定的记忆、技能和工具。工具返回后，[Perception](agent/core/perception/perception_engine.py) 重新组装输入，保留 P0、P1 内容，由 [Admission](agent/core/perception/perception_admission.py) 决定 P2 历史的展示形式。启用 [Anchor](agent/core/perception/perception_anchor.py) 时，上次实际输入用量达到阈值且未压缩历史超过保留轮数，才会尝试压缩较早的轮次。

模型请求失败时，重试复用同一份输入。上面的计算器示例如果额外重试一次，就有 1 轮对话、2 次输入构建、3 次主模型请求和 1 次工具执行。[LoopConfig](agent/types/agent_loop.py) 默认每轮最多迭代 1000 次，每次请求最多额外重试 2 次。

### 不连真实模型也能跟一遍

在仓库根目录运行下面的测试。它用预设的模型回复、真实的计算器和临时 SQLite，验证开启和关闭记忆时的工具清单、计算结果与落库记录。

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/core/test_runtime.py::test_runtime_capability_matrix_and_committed_tool_facts
```

用调试器打开 [这个测试](tests/core/test_runtime.py)，在 `CalculatorModel.chat` 打断点。第一次看 `tools` 中的计算器，第二次看 `messages` 末尾的工具结果。想看重试如何计数，可运行 [test_retry_reuses_context_and_tool_results_start_a_new_iteration](tests/test_gateway_loop.py)。

## 想改功能，先找哪个文件

找**行为**看 [agent/core](agent/core)，找**字段和默认值**看 [agent/types](agent/types)，找**输入和预期结果**看 [tests](tests)。

| 我想改…… | 先打开 | 接着看 |
| --- | --- | --- |
| 启动参数、默认开关 | [agent/main.py](agent/main.py) | [RuntimeConfig](agent/types/runtime.py)、[运行配置示例](runtime-config.example.json) |
| 网页输入框、消息显示 | [ChatView.vue](frontier/src/views/ChatView.vue) | [聊天组件](frontier/src/components/chat)、[聊天状态](frontier/src/stores/chat.ts) |
| 右栏显示的执行步骤 | [事件转文字](frontier/src/utils/emitMapper.ts) | [按轮次分组](frontier/src/stores/loop.ts)、[后端事件](agent/core/agent_loop_trace.py) |
| 观察页里的记录 | [ObserveView.vue](frontier/src/views/ObserveView.vue) | [请求轨迹](frontier/src/api/traces.ts)、[后端查询入口](agent/core/gateway/http_api.py) |
| 平台接入、消息格式 | [渠道注册](agent/core/channel/registry.py) | [渠道实现](agent/core/channel)、[统一消息字段](agent/types/channel.py) |
| 同一会话的排队和并行数 | [SessionQueue](agent/core/gateway/session_queue.py) | [GatewayConfig](agent/types/gateway.py)、[并发测试](tests/test_gateway_loop.py) |
| 模型选择、重试次数和迭代上限 | [模型注册](agent/core/model/registry.py) | [LoopConfig](agent/types/agent_loop.py)、[重试位置](agent/core/agent.py) |
| 系统提示词、哪些历史发给模型 | [PromptConfig](agent/types/prompt.py) | [上下文组装](agent/core/perception/perception_engine.py)、[历史压缩](agent/core/perception/perception_anchor.py) |
| 新增本地工具 | 参照 [计算器](agent/core/tools/calculator_tools.py)，在 [LocalTools](agent/core/tools/local.py) 注册 | [工具注册](agent/core/tools/module.py)、[动作策略](agent/types/builtin_tools.py) |
| 工具执行、超时和防重 | [TurnTools.execute](agent/core/action/runtime.py) | [调用检查](agent/core/action/policy.py)、[结果记录](agent/core/action/trace.py) |
| 技能列表与正文 | [SkillRegistry](agent/core/skills/registry.py) 扫描数据目录下的 `skills/*/SKILL.md` | [use_skill](agent/core/skills/skill_tool.py) 按需读取正文 |
| 定时任务和邮件唤醒 | [CronScheduler](agent/core/cron/scheduler.py) | [邮件模块](agent/core/mail)，任务会通过 `Gateway.submit` 进入普通消息队列 |
| 历史对话如何保存、恢复 | [session_store.py](agent/core/storage/sqlite/session_store.py) | [消息与会话字段](agent/types/conversation.py)、[数据库装配](agent/core/storage/sqlite/runtime_storage.py) |

### Action 怎么执行工具

**Tools 管“有哪些工具”，Action 管“这次调用怎么执行”。** 以「每天九点提醒我喝水」为例，模型决定调用定时任务工具后，按下面四步读代码。

1. [Tools.load](agent/core/tools/module.py) 在启动时登记工具名、参数和使用说明。每轮对话开始时，`bind` 给这轮准备一份工具清单。邮件通知的 `notify` 清单为空，直接请求也会被拦下。
2. [check_request](agent/core/action/policy.py) 检查参数、权限和本轮次数。高风险或需要审批的调用会被拒绝。
3. [TurnTools.execute](agent/core/action/runtime.py) 按请求顺序调用工具。查看提醒属于读，新增提醒属于写。即时写入先在 `action_writes` 登记，同一轮重复提交相同参数或调用编号，只执行一次。
4. [ActionTrace.finish](agent/core/action/trace.py) 生成一条 `ToolCall`。模型读结果中的 `text`，观察页面读执行事件，会话提交时把调用保存到 `tool_calls`。

**遇到超时怎么办？** 停止等待时，后台操作可能还在运行。先查看提醒列表确认结果。标记为 `unknown` 的写入会继续拦截同一用户范围、同一工具、相同参数的请求，重启后也一样。通过 `action_writes.call_id` 可以关联已保存的 `tool_calls.tool_call_id`。系统不会自动重试或解除这条记录。

**想加一个工具？** 参考 [CalculatorTool](agent/core/tools/calculator_tools.py) 写参数和 `execute`，在 [builtin_tools.py](agent/types/builtin_tools.py) 声明读写、权限和超时，再交给对应模块的 `get_tools()`。现成的离线示例见 [工具测试](tests/action/test_tools.py)。

### 两个看起来相似的入口

- **聊天界面**在 [frontier/](frontier)。回答来自 `POST /api/chat`，右栏过程来自 [GET /api/events](frontier/src/api/events.ts)。右栏出现 `turn_end` 表示模型已给出答案，此时还要提交数据库。
- **评测看板**在 [frontend/golden-dashboard/](frontend/golden-dashboard)，由 [serve_golden_dashboard.py](scripts/serve_golden_dashboard.py) 启动。评测脚本集中在 [scripts/](scripts)，其中 [evaluation_agent.py](scripts/evaluation_agent.py) 复用正式的 `Agent.run_turn`。

| 数据 | 本机位置 | 内容 |
| --- | --- | --- |
| 日常运行 | `data/agent.db` | 由 [schema.sql](agent/core/storage/sqlite/schema.sql) 在空库直接建表。启动不会导入历史库或评测数据。 |
| 上下文压缩 | `data/evals/context/context.db` | 保留 v3 的 60 题 × 长短两种上下文 × 原文与压缩两种输入，共 240 次。汇总和复核报告见同级 `reports/`。 |
| 记忆题库 | `data/evals/memory/datasets/` | 三版记忆行为题和三版日常记忆题，包含参考答案或判断标准。以后重新测评的结果写入 `data/evals/memory/runs/`。 |

在仓库根目录执行 `python scripts/serve_golden_dashboard.py`，打开 http://127.0.0.1:8765 查看压缩实验和单题详情。看板只展示已经运行过的实验，记忆题库直接查看 JSON。

<details>
<summary>要看评测代码时，按问题选入口</summary>

| 想知道什么 | 运行实验的代码 | 读取结果的代码 |
| --- | --- | --- |
| 同一批题换一种上下文设置，回答和用量怎样变化？ | [黄金题库对照实验](scripts/run_golden_ablation.py) | [配对质量与用量报告](scripts/report_golden_ablation.py) |
| 上次会话提炼的经验卡片能否帮到下次答题？ | [跨会话记忆实验](scripts/run_golden_memory.py) | [卡片实验报告](scripts/report_golden_memory.py) |
| 连续处理日常任务时，助手如何使用和修正记忆？ | [日常记忆测评](scripts/run_daily_memory_eval.py) | [核对评分和卡片记录](scripts/daily_memory_reporting.py) |
| 从测试渠道发一条消息，正式 Agent 实际走了哪些步骤？ | [正式链路探针](scripts/probe_real_agent.py) | [探针结果汇总](scripts/summarize_real_agent.py) |

</details>

## 聊天记录和长期记忆怎么配合

聊天记录回答「这段对话说过什么」，长期记忆回答「这次需要参考哪些以前的信息」。默认数据库是 `data/agent.db`。关闭长期记忆后，历史对话仍会保存，重启后可以继续聊。

| 时机 | 记忆模块做什么 | 对应代码 |
| --- | --- | --- |
| 本轮开始 | 读取适用文档，按问题找相关经验。固定这份内容，后续迭代复用。 | [Memory.freeze](agent/core/memory/memory.py) → [MemoryContextLoader](agent/core/memory/memory_context_loader.py) |
| 模型要查细节 | `memory_search` 找线索，`memory_read` 按引用读原文。 | [记忆工具](agent/core/memory/tools.py) → [检索实现](agent/core/storage/sqlite/memory_retrieval.py) |
| 模型要改记忆 | `memory_edit` 暂存已有卡片的修改，正常完成这一轮时一起提交。个人手册 `MEMORY.md` 的编辑即时生效。 | [MemoryEditor](agent/core/memory/edit.py) → [MemoryTurnCommitter](agent/core/memory/commit.py) |
| 对话保存后 | 后台按批次或空闲时间处理历史，提炼候选卡片并核对来源。 | [调度](agent/core/storage/sqlite/memory_review_scheduler.py) → [后台处理](agent/core/memory/memory_review_worker.py) → [审核](agent/core/memory/memory_batch_reviewer.py) → [保存卡片](agent/core/storage/sqlite/memory_review_committer.py) |

为什么 `/new` 后还能想起以前的经验？新会话换了 `session_id`，但同一用户的[记忆归属](agent/core/memory/memory_scope.py)可以保持不变。[跨会话测试](tests/memory/test_memory_recall_lifecycle.py)用「怎样在 Windows 项目运行 pytest」演示了这个过程。

## 启动与验证

[main.py](main.py) 转到 [agent/main.py](agent/main.py) 读取参数。[build_runtime](agent/core/runtime.py) 把模型、工具、记忆、存储和网关接起来，`AgentRuntime.start()` 再启动后台任务。显式命令行开关优先于 `--config` 的 JSON，未指定的值使用默认配置。

下面的命令在仓库根目录执行。使用 Python 3.11 和 Node.js 24。已有虚拟环境可以跳过第一行。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
npm.cmd --prefix frontier ci
```

离线测试可以直接运行。要体验真实聊天，把 [.env.example](.env.example) 复制为 `.env` 并填入模型配置。启动时也会检查已配置的消息平台和定时任务。

```powershell
# 终端聊天
.\.venv\Scripts\python.exe main.py --cli

# 网页聊天，分别在两个终端启动后端和前端
.\.venv\Scripts\python.exe main.py
npm.cmd --prefix frontier run dev
```

开发时打开 `http://localhost:5173`。[Vite](frontier/vite.config.ts) 把 `/api` 请求转到后端，默认端口为 8000。修改端口时同步检查 [前端连接配置](frontier/src/types/config.ts)。

```powershell
# 后端测试、前端测试、前端类型检查与构建
.\.venv\Scripts\python.exe -m pytest -q
npm.cmd --prefix frontier test
npm.cmd --prefix frontier run build
```

## 从 PR 到生产部署

1. 向 `main` 提交 PR 后，[EthBot CI](.github/workflows/ci.yml) 并行运行 Python 测试和 Frontier 测试与构建。两项结束后，只要工作流未取消，DeepSeek 就会审查 PR 差异。三项检查通过后，由仓库所有者复核并手动合并。分支与审查规则见 [AGENTS.md](AGENTS.md)。
2. 推送到 `main` 会触发 [Deploy EthBot](.github/workflows/deploy.yml)。工作流也支持手动运行，只有 `main` 可以执行生产部署。重新测试、构建通过后，用 SSH 和 rsync 将后端与前端构建产物同步到 `/opt/ethbot`，保留服务器上的 `.env`、`data/` 和 `.venv/`。同步使用 `--delete`，同步范围内仅在服务器存在的文件会被删除。
3. 部署需要 Actions Secrets `SSH_HOST`、`SSH_PRIVATE_KEY` 和 `SSH_KNOWN_HOSTS`。可选的 `SSH_USER`、`SSH_PORT` 默认分别为 `root`、`22`。部署账号需能管理系统用户和 systemd 服务。脚本按依赖变化更新虚拟环境，重启 [ethbot.service](deploy/ethbot.service)，后端进程以 `ethbot` 用户运行。
4. 在对应提交的 Actions 记录里查看部署作业。脚本检查服务处于活动状态，并从服务器本机请求 `http://127.0.0.1:8000/api/status`，收到 `200` 或 `401` 即通过。公网访问、模型回答和消息平台回送需要另外验证。
