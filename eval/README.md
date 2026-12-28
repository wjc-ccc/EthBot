# EthBot 记忆系统 8 阶段评测基准（`eval/`）

本目录为 EthBot 记忆模块的独立评测基准与回归套件，参考 **TencentDB Agent Memory** 的分层记忆设计思路（`L0 原始会话/工具/文档 → L1 原子卡片 → L2 场景索引 → L3 核心画像与偏好`），同时保留并增强 EthBot 原生优势（工具观测原文保真、`slot_key` / `superseded` 跨会话冲突覆写、每轮主动检索与被动召回双路径）。

评测严格遵循 **8 阶段 RAG 诊断链路**、**冻结版本与超参数清单**、**三元组（Triad）防回归样本集**与**全量候选变化表（Candidate Funnel Table）**，逐样本定位答案首次消失阶段（`first_drop_stage`）。

---

## 1. 目录结构

```text
eval/
├── README.md                          # 本文档
├── schemas.py                         # 强类型契约：冻结超参数、Golden 样本、S1~S8 记录、候选变化表
├── rubric.py                          # 15 项硬性验收门槛（对标并超越 TencentDB Agent Memory）
├── benchmarks/                        # 四大权威与自研基准对齐套件（PersonaMem/LoCoMo/LongMemEval/Triad）
│   ├── materialize.py                 # 官方基准确定性物化与分层抽样脚本
│   ├── ingestor.py                    # 生产同款 MemoryExtractor/Reviewer 入库与磁盘提取缓存
│   ├── auditor.py                     # 8 阶段跨基准审计器与官方裁判/打分器
│   └── runner.py                      # 四基准统一 CLI 与总览对比报告生成器
├── datasets/
│   ├── loader.py                      # 可复现 SQLite 评测世界装配器与 DB 内容指纹计算
│   ├── personal_agent_golden_v1.json  # 36 条三元组 Golden 数据集（48 张卡片 + L0 会话/工具 + 长手册）
│   └── benchmarks/                    # 官方物化子集（PersonaMem 49 + LoCoMo 50 + LongMemEval 36）
├── pipeline/
│   ├── cached_embedding.py            # OpenCode Go 模型装配、SQLite float32 向量缓存、离线向量器
│   ├── stage_auditor.py               # 8 阶段审计器（兼容 v0/vNext/v2，召回/搜索双路径，三基线模式）
│   ├── funnel_table.py                # 候选变化表与中文 Markdown 报告渲染器
│   └── runner.py                      # CLI 入口（单次评测、基线对比、超参数网格扫描）
└── reports/                           # 已归档基线、超参数扫描与最终实测报告（含 reports/benchmarks/）
```

> 注：向量磁盘缓存位于 `eval/.cache/`，已通过 `.gitignore` 忽略，绝不提交至仓库；所有模型密钥均从本地 `.env` 或进程环境变量加载，禁止硬编码或写入报告。

---

## 2. 8 阶段 RAG 诊断链路与冻结超参数

每次评测运行都会先冻结 `FrozenHyperparametersItem`（数据集版本、SQLite Schema 哈希、Chunk 版本、Query 改写版本/模式、Embedding 模型、Rerank 模式、主答题模型、独立裁判模型、Top-N、RRF 参数、权重、相似度阈值、L2/L3 预算），随后按以下 8 阶段逐样本记录：

| 阶段 | 名称 | 核心核验内容 |
| :---: | --- | --- |
| **S1** | 文档与数据库 (`doc_db`) | 目标卡片/文档/消息/工具输出在库内存在、归属正确 scope、状态有效；可选抽检主模型对原始资料的可答性 |
| **S2** | 切片完整度 (`chunk`) | `MemoryChunker` 按 Markdown 标题层级原子保留问答对、表格与代码块；校验无 Q/A 拆散与围栏破损 |
| **S3** | Query 改写 (`query_rewrite`) | 支持 `off / rule / llm` 三档；改写后置实体护栏校验 `required_entities` 留存率与跨项目意图识别 |
| **S4** | 鉴权与过滤 (`filter`) | `scope_key` 隔离、`active/superseded/disabled/deleted` 状态过滤、L3 常驻去重、单/跨项目主体路由 |
| **S5** | 双路召回 (`dual_recall`) | 分别记录 BM25 排名/得分、Embedding 向量排名/余弦相似度，以及命中路径（`both / bm25_only / vector_only / pinned_l3 / none`） |
| **S6** | 融合排序 (`fusion`) | 透明记录融合方法（`weighted_rrf` / `weighted_score`）、权重参数、单路贡献分、有界成熟度校准与融合后名次 |
| **S7** | Rerank / Top-N (`rerank`) | 无外部 Rerank 模型时采用 `PassThroughReranker`（`rank_delta=0`），重点通过超参数扫描优化 Top-N、阈值与融合权重，并计算 `Recall@TopN`、`MRR`、`NDCG@TopN` |
| **S8** | 入上下文与端到端 QA (`llm_context`) | 经生产一致的 `PerceptionBuilder` 构建发往 LLM 的实际消息；核验目标入上下文率、字符压缩率（对比 `full_dump`）、零禁入泄漏，以及主模型端到端 QA + 独立裁判评分 |

---

## 3. 三元组 Golden 数据集（`personal-agent-golden-v1`）

数据集包含 48 张跨 2 个身份 scope（`u_eval` 与越权隔离对照用户 `u_other`）的 L1/L3 记忆卡片、3 段 L0 会话历史（含工具调用输出）与 `MEMORY.md` + 3,210 字 `RUNBOOK.md` 长文档（全量灌注基线 `full_dump_chars = 12,756` 字），设计 36 条三元组测试题：

- **`bad_case`（8 条）**：直击 v0 诊断暴露的核心痛点（口语表达鸿沟、实体保护改写、跨项目多跳组装、长文档 Q/A 表格代码块截断、过期版本替换过滤、L3 Persona 隐式个性化、L0 工具调优日志检索）。
- **`category_sibling`（18 条）**：按 Bad Case 定性归类后扩充的同类兄弟题，覆盖 6 大能力类别（`intent_rewrite`、`expression_gap`、`chunk_structure`、`metadata_filter`、`multi_hop_assembly`、`persona_application`），验证泛化而非单题过拟合。
- **`counter_regression`（10 条）**：易被优化波及的反方向回归护栏（`chitchat_abstention` 闲聊零误召回、`unanswerable_abstention` 未知题诚实拒答、`cross_project_isolation` 跨项目零串扰、`cross_scope_isolation` 跨用户零泄漏、`deleted_disabled_guard` 删除/停用卡零泄露、`exact_keyword_id_anchor` 精确 ID 锚定、`temporary_override_precedence` 本轮临时指令优先于全局偏好）。

---

## 4. 实测基准对比（OpenCode Go：`deepseek-v4.1-flash` + `qwen3-embedding-8b`）

> 标杆参照：TencentDB Agent Memory 公开 PersonaMem 指标为 `48%（无记忆）→ 76%（开启记忆，+59% 相对提升）`，上下文压缩约 `~61%`。

| 运行版本 / 标签 | 记忆架构 | Recall@TopN | MRR | NDCG@TopN | 上下文命中 | 均上下文字符 | 压缩率 | 全集 E2E QA | Persona QA | 禁入泄漏 | 负样本 FP | 15 项门禁 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `baseline_no_memory` | 无记忆基线 | 0.0% | 0.000 | 0.000 | 0.0% | 0 | 100.0% | 25.0% | 40.0% | 0 | 0 | **FAIL** |
| `baseline_full_dump` | 全量硬灌基线 | 100.0% | 1.000 | 1.000 | 100.0% | 12,795 | 0.0% | 75.0% | 80.0% | 3 | 0 | **FAIL** |
| `v0_baseline` | 重构前 EthBot v0 (`top_n=3, k=60`) | 89.0% | 0.857 | 0.838 | 90.2% | 5,960 | 53.3% | 86.1% | 80.0% | 0 | 1 | **FAIL** |
| `vNext_rule_n3` | 分层 vNext (`top_n=3, k=40, rule`) | **100.0%** | **0.982** | **0.987** | **100.0%** | **4,501** | **64.7%** | **100.0%** | **100.0%** | **0** | **0** | **PASS** |
| `vNext_rule_n5`（默认） | 分层 vNext (`top_n=5, k=40, rule`) | **100.0%** | **0.982** | **0.987** | **100.0%** | **4,847** | **62.0%** | **100.0%** | **100.0%** | **0** | **0** | **PASS** |
| `vNext_llm_n5` | 分层 vNext (`top_n=5, k=40, llm`) | **100.0%** | **0.982** | **0.986** | **100.0%** | **4,839** | **62.1%** | **100.0%** | **100.0%** | **0** | **0** | **PASS** |

### 关键改进归因

1. **L3 画像常驻 + L2 实时场景索引 + 超长项目文档大纲化**：
   - 将 `profile` 卡纳入 L3 `<memory-persona>`（预算 `4 张 / 700 字`）并与 L1 召回去重，`Persona QA` 从 `80.0%` 提升至 `100.0%`（对比无记忆 `40.0%` 实现 `+150%` 相对提升），同时消除 `CR-08` 对时区画像卡的负样本误召回（`FP: 1 → 0`）。
   - 超长项目文档（>1,600 字）自动通过 `outline_markdown` 注入紧凑目录，平均上下文从 `5,960` 字压缩至 `4,501~4,847` 字（压缩率 `62.0%~64.7%`，超越 TencentDB ~61% 标杆）。
2. **结构化 Chunk 切分 + Chunk 级 BM25**：
   - 新增 `MemoryChunker`（`memory-chunk-v1`）按 Markdown 标题、表格、围栏代码块原子切分，并保留精准 `chunk.offset`；`S2 切片完整度` 由 `91.7%` 提升至 `100.0%`，`BC-05 / BC-08 / CS-07 / CS-08` 均一次命中并答对。
3. **在线 Embedding 超时修复 + 有界成熟度校准 + 4 字段加权 FTS5**：
   - 修复 v0 在线向量默认 `3.0s` 超时（实测 `qwen3-embedding-8b` 冷启 `14.0s` / 热启 `3.7s`），升级为 `15.0s`（后台 `30.0s`）+ 进程内 LRU 查询向量缓存。
   - 修复 v0 经验成熟度乘子（最高 `+50%`）在平坦 RRF 区间碾压 `#1` 精确事实卡的缺陷，采用有界 `rrf_maturity_scale=0.08` 与软 `entity_match_boost=0.12`，`MRR` 从 `0.857` 升至 `0.982`，`NDCG` 从 `0.838` 升至 `0.987`。
4. **实体保护型 Query 改写与元动词防漂移**：
   - `MemoryQueryRewriter`（`memory-rewrite-v1`）对受保护实体做后置自动补回（实体留存率 `100.0%`），并约束 LLM 改写禁止在 `semantic_query` 中注入“查询/查找/记录/详情”等元动词模板，避免无关负样本在向量空间向“检索/查询”类卡片漂移（`vNext_llm_n5` 误召回 `FP: 2 → 0`）。

---

## 5. 无 Rerank 模型下的超参数网格实验结论（12 组扫描）

详细数据见 [`eval/reports/vNext_sweep_best.md`](reports/vNext_sweep_best.md)：

- **L2/L3 分层消融**：关闭 L3 画像与 L2 场景（`config-01`）时 `Recall@3=96.3%、MRR=0.940、FP=1 (FAIL)`；开启后 `Recall=100.0%、MRR=0.982、FP=0 (PASS)`。
- **`top_n` 并非固定为 3 最佳**：`top_n=3` 与 `top_n=5` 在当前 36 题均达 `100% Recall / 100% E2E QA`，其中 `top_n=3` 压缩率更高（`64.7%`），而 `top_n=5`（配合 `recall_max_chars=2400` 字符护栏）在保持 `62.0%` 压缩率的前提下为 4~5 卡复杂多跳查询保留了冗余空间；当 `top_n=8` 时压缩率跌破 `60%`（`59.8%`）且无排序收益。因此生产默认采用 `experience_limit=5, recall_max_chars=2400`。
- **向量相似度阈值 `vector_min_similarity`**：`0.42` 触发 2 条负样本误召回（`FP=2, FAIL`）；`0.48` 位于零误召回（`FP=0`）与 `100%` 语义召回的稳健平衡点。
- **融合常数与权重**：`rrf_k=40, bm25_weight=1.0, vector_weight=1.2`（`MRR=0.982, NDCG=0.987`）优于旧版 `rrf_k=60, bm25_weight=1.2, vector_weight=1.0`（`MRR=0.964, NDCG=0.970`）；`weighted_score` 与 `weighted_rrf` 表现接近，默认采用更抗分数量纲波动的 `weighted_rrf`。
- **Query 改写消融**：即使关闭改写（`rewrite_mode=off`）仍达 `Recall@5=100.0%`（`MRR=0.958`）；开启通用领域同义桥接（`rewrite_mode=rule`）后 `MRR` 提升至 `0.982` 且零额外模型延迟；开启 `rewrite_mode=llm` 时具备实体保护后置校验，实体留存率 `100%`。

---

## 6. 快速运行命令

### 6.1 环境变量配置（OpenCode Go）

评测自动读取根目录 `.env` 或已有进程环境变量（不覆盖已注入变量）：

```bash
export DEEPSEEK_API_KEY="<your-opencode-go-key>"
export MEMORY_EMBEDDING_API_KEY="<your-opencode-go-key>"
# 默认端点 https://opencode.ai/inference/go/openai/v1
# 默认主/裁判模型 deepseek-v4.1-flash，默认向量模型 qwen3-embedding-8b
```

### 6.2 纯离线冒烟评测（零网络、零费用、CI 友好）

```bash
python -m eval.pipeline.runner --offline --label offline_smoke --out-dir /tmp/ethbot_eval_out
```

### 6.3 在线完整 8 阶段评测（含 S1 原文可答性抽检 + S8 端到端 QA 与独立裁判）

```bash
python -m eval.pipeline.runner \
  --mode memory \
  --label vNext_rule_n5 \
  --check-doc-answerability \
  --top-n 5 --rrf-k 40 --rrf-candidate-limit 30 \
  --bm25-weight 1.0 --vector-weight 1.2 \
  --fusion-method weighted_rrf --vector-min-sim 0.48 \
  --rewrite-mode rule \
  --compare eval/reports/baseline_no_memory.json \
  --compare eval/reports/baseline_full_dump.json \
  --compare eval/reports/v0_baseline.json \
  --out-dir eval/reports
```

### 6.4 无 Rerank 模型超参数网格扫描（12 组配置）

```bash
python -m eval.pipeline.runner --sweep --label vNext_sweep --out-dir eval/reports
```

---

## 7. 四大权威与自研基准严格对齐 TencentDB Agent Memory（`eval/benchmarks/`）

为严格验证 EthBot 分层记忆（`L0 原始会话/工具/文档 ↔ L1 原子卡片 ↔ L2 场景索引 ↔ L3 紧凑画像与偏好`）在公开学术基准上对标并超越 **TencentDB Agent Memory**，新增 `eval/benchmarks/` 评测子系统与三套官方物化基准（连同自研 `Triad v1` 共 **171 条样本**）：

- **`PersonaMem-v1 (32k Official)`（49 题）**：覆盖全部 7 类官方 `question_type`，严格按每题 `end_index` 因果截断历史上下文（`0` 因果泄漏），采用官方 `extract_personamem_answer` 四选一精确匹配。TencentDB 公开标杆：`76.10%`（约 `61%` 上下文压缩）。
- **`LoCoMo-10 (Official Subset)`（50 题）**：在完整带时间戳长程双人会话（`conv-26` 19 会话 / 419 轮、`conv-41` 32 会话 / 663 轮）上按 5 大类别分层抽样（每类 10 题，含 Cat 5 对抗拒答）。TencentDB 公开标杆：`78.05%`（Zep：`78.94%`）。
- **`LongMemEval (ICLR 2025 Official Subset)`（36 题）**：在 ~20 会话“大海捞针”真实长程世界中覆盖全部 6 大能力与 `_abs` 拒答，采用官方 `get_anscheck_prompt` 裁判。验收标杆：`> 80.0%`。
- **`Personal Agent Triad v1 (CN/ACL/Tool)`（36 题）**：中文工程排障、跨用户/跨项目 ACL 隔离、工具输出保真与三元组护栏（15 项硬门禁）。

### 7.1 四基准统一真机实测结果（`deepseek-v4.1-flash` + `qwen3-embedding-8b`，无外部 Rerank）

详细分数据集报告见 [`eval/reports/benchmarks/master_summary_v2_final.md`](reports/benchmarks/master_summary_v2_final.md)（完整三版对照：`baseline_no_memory` → `v1_baseline` → `v2_final`）：

| 基准数据集（共 171 样本） | 无记忆基线 | EthBot v1（改进前） | TencentDB 参考标杆 | **EthBot v2（`v2_final` 统一版）** | 对比 TencentDB | 较 v1 提升 | 上下文压缩率（均字数） |
| --- | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| `PersonaMem-v1 (32k Official, 49)` | 59.2% | 42.9% | 76.10% (~61% 压缩) | **83.7%** (`41/49`) | **+7.6pt** | **+40.8pt** | **91.3%** (`9,980c`) |
| `LoCoMo-10 (Official 5 Cats, 50)` | 20.0% | 26.0% | 78.05% (Zep 78.94%) | **84.0%** (`42/50`) | **+6.0pt** (+5.1pt vs Zep) | **+58.0pt** | **93.2%** (`5,480c`) |
| `LongMemEval (ICLR 2025, 36)` | 11.1% | 27.8% | 80.00% | **86.1%** (`31/36`) | **+6.1pt** | **+58.3pt** | **97.5%** (`7,438c`) |
| `Personal Agent Triad v1 (36)` | 25.0% | 86.1% (v0) | 76.10% / ~61% | **100.0%** (`36/36`, Persona **100.0%**) | **15/15 PASS** | **+13.9pt** | **57.1%** (`5,800c`) |

#### `v2_final` 细分能力跃升（v1 → v2）

- **PersonaMem-v1**：`generalizing_to_new_scenarios` `25.0% → 100.0%`、`provide_preference_aligned_recommendations` `60.0% → 100.0%`、`recall_user_shared_facts` `25.0% → 100.0%`、`recalling_the_reasons_behind_previous_updates` `57.1% → 100.0%`、`track_full_preference_evolution` `42.9% → 92.9%`（0 因果泄漏）。
- **LoCoMo-10**：`temporal` `0.0% → 90.0%`、`open_domain_inference` `10.0% → 90.0%`、`multi_hop` `20.0% → 80.0%`、`single_hop` `0.0% → 70.0%`、`adversarial_abstention` `90.0%`（S1~S7 零漏损）。
- **LongMemEval**：全部 6 大能力均达 `83.3%~100.0%`——`single-session-user` `50.0% → 100.0%`、`single-session-assistant` `16.7% → 83.3%`、`single-session-preference` `0.0% → 83.3%`、`multi-session` `33.3% → 83.3%`、`temporal-reasoning` `16.7% → 83.3%`、`knowledge-update` `50.0% → 83.3%`。

### 7.2 按 8 阶段链路定位的 v1 Bad Case 根因与 v2 架构重构

1. **S1 提炼与校验层（`doc_db`）**：
   - *v1 痛点*：英文对话被译成中文触发 `claim_without_source_overlap`（Persona 4 拒卡 93.8%）；对话中命名人物被 `third_party_subject` 拒收（LoCoMo 拒 45 张）；英文数词（`ten`/`second`）与相对日期换算（`yesterday → 2023-05-07`）触发 `unsupported_numeric_claim`（LongMemEval 拒 29 张）；`MemoryEmbeddingWorker` 写向量覆盖历史 `updated_at`。
   - *v2 修复*：升级 `memory_extraction_prompt` 强制同语种提炼、绝对日期 `[YYYY-MM-DD]` 锚定、命名人物存为 `ongoing_fact(subject=<Name>)` 并保留偏好演化原因；`memory_claim_evidence.py` 与 `memory_batch_reviewer.py` 支持英文数词与轮次时间戳换算日期锚点（同时保持对伪造数字 100% 拦截）；`MemoryEmbeddingWorker` 缓存向量时保持 `now=current.updated_at`。
2. **S2/S8 渲染与 L3/L2 分层密度（`chunk` / `llm_context`）**：
   - *v2 升级*：新增 `render_card_compact()` 对 L3 常驻画像/偏好高密度渲染并内联 `(Previously/演化前: ...)` 演化脉络；L2 `scene_index()` 展示更替演化次数并支持 `memory_read("scene:<subject>")` 下钻。
3. **S3 意图改写（`query_rewrite`）**：
   - *v2 升级*：`MemoryQueryRewriter` 升级至 `memory-rewrite-v2`，新增双语 `temporal`、`evolution`、`multi_hop` 意图识别与 `sub_queries` 子查询拆解，并修正意图优先级避免大写缩写（如 `LGBTQ`）抢占 `temporal` 判定。
4. **S4 鉴权与演化感知过滤（`filter`）**：
   - *v2 升级*：`evolution` / `temporal` 意图放行非 L3 已覆盖槽位的 `superseded` 历史版本并显式标注 `[历史已更替]`，常规查询继续严格拦截 `superseded`/`disabled`/`deleted`。
5. **S5/S6/S7 双语词法、主体剥离与 RRF 融合（`dual_recall` / `fusion` / `rerank`）**：
   - *v2 升级*：补齐英文停用词与轻量保守词干归一化（`_english_stem`，保护技术路径与错误码）；Stage 4 显式主体过滤后，Stage 5a 从 BM25 查询中剥离已过滤主体名消除同人名噪声；支持 `sub_queries` 多向量取优与意图自适应 RRF 权重（`rrf_k=15, vector_weight=1.8, vector_min_similarity=0.46`），并在 Top-4 后增加单泛词低余弦低相对分纯 BM25 尾噪声护栏。
6. **L0+L1 协同历史对话片段召回（`<memory-episodes>`）**：
   - *v2 新增*：`MemoryRetriever.recall_episodes()` 基于 BM25 + 向量 RRF 协同检索带时间戳的 L0 原始轮次，具备**软会话衰减贪心多样性重排（$0.78^k$）**、**长助手回复定量/预算双窗摘录**（解决 2,800 字方案后段 `$2,000` 预算被标题段截断）、单卡源引用互补去重、时序题正序排列以及闲聊/跨用户零误触发门控。
7. **评测基础设施加速**：`CachedEmbeddingService` 升级为 SQLite `float32` 二进制块缓存（`eval/.cache/embeddings_cache.db`），避免 114 MB JSON 全量重写。

### 7.3 四基准复现命令

```bash
# 纯离线冒烟（零网络、零费用）
python -m eval.benchmarks.runner --datasets personamem locomo longmemeval triad_v1 --offline --skip-llm --label offline_smoke --out-dir /tmp/ethbot_bench_smoke

# 完整 4 基准真机回归（OpenCode Go: deepseek-v4.1-flash + qwen3-embedding-8b）
python -m eval.benchmarks.runner --datasets personamem locomo longmemeval triad_v1 --mode memory --label v2_final --memory-version v2 --max-workers 6 --out-dir eval/reports/benchmarks
```

