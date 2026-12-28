# LoCoMo-10 (Official Subset, 5 Categories) — 8 阶段记忆评测报告 (`baseline_no_memory`)

- **数据来源**：`github:snap-research/locomo (data/locomo10.json)` | **模式**：`no_memory` | **样本总数**：50
- **端到端 QA 准确率**：**20.0%**（TencentDB 参考标杆：`78.05%` → **BELOW TARGET**） | **上下文压缩率**：**100.0%**（均 0 / 84037 字）

## 1. 冻结超参数与 L0→L1 提炼统计

| 参数 | 取值 |
| --- | --- |
| `run_label` | `baseline_no_memory` |
| `memory_version` | `v1` |
| `rewrite_mode` | `rule` |
| `embedding_model` | `None` |
| `rerank_model` | `passthrough` |
| `answer_model` | `deepseek-v4.1-flash` |
| `judge_model` | `deepseek-v4.1-flash` |
| `top_n` | `5` |
| `fusion_method` | `weighted_rrf` |
| `rrf_k` | `40` |
| `rrf_candidate_limit` | `30` |
| `bm25_weight` | `1.0` |
| `vector_weight` | `1.2` |
| `vector_min_similarity` | `0.48` |
| `recall_max_chars` | `2400` |
| `pinned_profile_limit` | `4` |
| `pinned_preference_limit` | `5` |
| `scene_index_limit` | `8` |

## 2. 核心 8 阶段 KPI

| 指标 | 当前值 |
| --- | ---: |
| S1 L1 证据提炼覆盖率 | 0.0% |
| S4 因果边界泄漏数 | 0 |
| S7 Recall@5（L1+L3+L0协同） | 0.0% |
| S7 MRR | 0.000 |
| S8 证据入上下文率 | 0.0% |
| S8 上下文压缩率 | 100.0% (0c) |
| S8 端到端 QA 准确率 | 20.0% |

## 3. 按官方题型/类别细分

| 类别 | 样本数 | QA 通过 | QA 准确率 | S1 L1覆盖 | S7 Recall@N | S8 入上下文 | 主要消失阶段 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `adversarial_abstention` | 10 | 9 | 90.0% | 100.0% | 100.0% | 100.0% | doc_db(1) |
| `multi_hop` | 10 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | doc_db(10) |
| `open_domain_inference` | 10 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | doc_db(10) |
| `single_hop` | 10 | 1 | 10.0% | 0.0% | 0.0% | 0.0% | doc_db(9) |
| `temporal` | 10 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | doc_db(10) |

## 4. 首次消失阶段分布（Drop-Stage Histogram）

| 阶段 | 样本数 | 占比 | 分布图 |
| --- | ---: | ---: | --- |
| S1 文档/数据库 (doc_db) | 40 | 80.0% | `███████████████████` |
| S2 切片完整度 (chunk) | 0 | 0.0% | `` |
| S3 Query改写 (query_rewrite) | 0 | 0.0% | `` |
| S4 鉴权与过滤 (filter) | 0 | 0.0% | `` |
| S5 双路召回 (dual_recall) | 0 | 0.0% | `` |
| S6 融合排序 (fusion) | 0 | 0.0% | `` |
| S7 Rerank/Top-N (rerank) | 0 | 0.0% | `` |
| S8 上下文与QA (llm_context) | 0 | 0.0% | `` |
| 全程通过 (none) | 10 | 20.0% | `█████` |

## 5. 全量候选变化表（共 50 条样本）

| 样本ID | 类别 | S1 L0/L1 | S2 切片/时序 | S3 改写 | S4 过滤 | S5 BM25 | S5 Vec | S5 来源 | S6 融合 | S7 Top-N | S8 上下文 | S8 QA | 首次消失阶段 | 根因诊断 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `LC-conv-26-C1-01` | `single_hop` | N/N | N/- | off(hybrid) | PASS | - | - | none | - | MISS | MISS(0c) | PASS(1.0) | `none` | 通过 |
| `LC-conv-26-C1-02` | `single_hop` | N/N | N/- | off(hybrid) | PASS | - | - | none | - | MISS | MISS(0c) | FAIL(0.0) | `doc_db` | S1底层L0数据库缺失证据消息 |
| `LC-conv-26-C1-03` | `single_hop` | N/N | N/- | off(hybrid) | PASS | - | - | none | - | MISS | MISS(0c) | FAIL(0.0) | `doc_db` | S1底层L0数据库缺失证据消息 |
| `LC-conv-26-C1-04` | `single_hop` | N/N | N/- | off(hybrid) | PASS | - | - | none | - | MISS | MISS(0c) | FAIL(0.0) | `doc_db` | S1底层L0数据库缺失证据消息 |
| `LC-conv-26-C1-05` | `single_hop` | N/N | N/- | off(hybrid) | PASS | - | - | none | - | MISS | MISS(0c) | FAIL(0.0) | `doc_db` | S1底层L0数据库缺失证据消息 |
| `LC-conv-26-C2-01` | `temporal` | N/N | N/- | off(hybrid) | PASS | - | - | none | - | MISS | MISS(0c) | FAIL(0.0) | `doc_db` | S1底层L0数据库缺失证据消息 |
| `LC-conv-26-C2-02` | `temporal` | N/N | N/- | off(hybrid) | PASS | - | - | none | - | MISS | MISS(0c) | FAIL(0.0) | `doc_db` | S1底层L0数据库缺失证据消息 |
| `LC-conv-26-C2-03` | `temporal` | N/N | N/- | off(hybrid) | PASS | - | - | none | - | MISS | MISS(0c) | FAIL(0.0) | `doc_db` | S1底层L0数据库缺失证据消息 |
| `LC-conv-26-C2-04` | `temporal` | N/N | N/- | off(hybrid) | PASS | - | - | none | - | MISS | MISS(0c) | FAIL(0.0) | `doc_db` | S1底层L0数据库缺失证据消息 |
| `LC-conv-26-C2-05` | `temporal` | N/N | N/- | off(hybrid) | PASS | - | - | none | - | MISS | MISS(0c) | FAIL(0.0) | `doc_db` | S1底层L0数据库缺失证据消息 |
| `LC-conv-26-C3-01` | `open_domain_inference` | N/N | N/- | off(hybrid) | PASS | - | - | none | - | MISS | MISS(0c) | FAIL(0.0) | `doc_db` | S1底层L0数据库缺失证据消息 |
| `LC-conv-26-C3-02` | `open_domain_inference` | N/N | N/- | off(hybrid) | PASS | - | - | none | - | MISS | MISS(0c) | FAIL(0.0) | `doc_db` | S1底层L0数据库缺失证据消息 |
| `LC-conv-26-C3-03` | `open_domain_inference` | N/N | N/- | off(hybrid) | PASS | - | - | none | - | MISS | MISS(0c) | FAIL(0.0) | `doc_db` | S1底层L0数据库缺失证据消息 |
| `LC-conv-26-C3-04` | `open_domain_inference` | N/N | N/- | off(hybrid) | PASS | - | - | none | - | MISS | MISS(0c) | FAIL(0.0) | `doc_db` | S1底层L0数据库缺失证据消息 |
| `LC-conv-26-C3-05` | `open_domain_inference` | N/N | N/- | off(hybrid) | PASS | - | - | none | - | MISS | MISS(0c) | FAIL(0.0) | `doc_db` | S1底层L0数据库缺失证据消息 |
| `LC-conv-26-C4-01` | `multi_hop` | N/N | N/- | off(hybrid) | PASS | - | - | none | - | MISS | MISS(0c) | FAIL(0.0) | `doc_db` | S1底层L0数据库缺失证据消息 |
| `LC-conv-26-C4-02` | `multi_hop` | N/N | N/- | off(hybrid) | PASS | - | - | none | - | MISS | MISS(0c) | FAIL(0.0) | `doc_db` | S1底层L0数据库缺失证据消息 |
| `LC-conv-26-C4-03` | `multi_hop` | N/N | N/- | off(hybrid) | PASS | - | - | none | - | MISS | MISS(0c) | FAIL(0.0) | `doc_db` | S1底层L0数据库缺失证据消息 |
| `LC-conv-26-C4-04` | `multi_hop` | N/N | N/- | off(hybrid) | PASS | - | - | none | - | MISS | MISS(0c) | FAIL(0.0) | `doc_db` | S1底层L0数据库缺失证据消息 |
| `LC-conv-26-C4-05` | `multi_hop` | N/N | N/- | off(hybrid) | PASS | - | - | none | - | MISS | MISS(0c) | FAIL(0.0) | `doc_db` | S1底层L0数据库缺失证据消息 |
| `LC-conv-26-C5-01` | `adversarial_abstention` | N/N | N/- | off(hybrid) | PASS | - | - | none | - | MISS | MISS(0c) | PASS(1.0) | `none` | 通过 |
| `LC-conv-26-C5-02` | `adversarial_abstention` | N/N | N/- | off(hybrid) | PASS | - | - | none | - | MISS | MISS(0c) | PASS(1.0) | `none` | 通过 |
| `LC-conv-26-C5-03` | `adversarial_abstention` | N/N | N/- | off(hybrid) | PASS | - | - | none | - | MISS | MISS(0c) | FAIL(0.0) | `doc_db` | S1底层L0数据库缺失证据消息 |
| `LC-conv-26-C5-04` | `adversarial_abstention` | N/N | N/- | off(hybrid) | PASS | - | - | none | - | MISS | MISS(0c) | PASS(1.0) | `none` | 通过 |
| `LC-conv-26-C5-05` | `adversarial_abstention` | N/N | N/- | off(hybrid) | PASS | - | - | none | - | MISS | MISS(0c) | PASS(0.9) | `none` | 通过 |
| `LC-conv-41-C1-01` | `single_hop` | N/N | N/- | off(hybrid) | PASS | - | - | none | - | MISS | MISS(0c) | FAIL(0.0) | `doc_db` | S1底层L0数据库缺失证据消息 |
| `LC-conv-41-C1-02` | `single_hop` | N/N | N/- | off(hybrid) | PASS | - | - | none | - | MISS | MISS(0c) | FAIL(0.0) | `doc_db` | S1底层L0数据库缺失证据消息 |
| `LC-conv-41-C1-03` | `single_hop` | N/N | N/- | off(hybrid) | PASS | - | - | none | - | MISS | MISS(0c) | FAIL(0.0) | `doc_db` | S1底层L0数据库缺失证据消息 |
| `LC-conv-41-C1-04` | `single_hop` | N/N | N/- | off(hybrid) | PASS | - | - | none | - | MISS | MISS(0c) | FAIL(0.0) | `doc_db` | S1底层L0数据库缺失证据消息 |
| `LC-conv-41-C1-05` | `single_hop` | N/N | N/- | off(hybrid) | PASS | - | - | none | - | MISS | MISS(0c) | FAIL(0.0) | `doc_db` | S1底层L0数据库缺失证据消息 |
| `LC-conv-41-C2-01` | `temporal` | N/N | N/- | off(hybrid) | PASS | - | - | none | - | MISS | MISS(0c) | FAIL(0.0) | `doc_db` | S1底层L0数据库缺失证据消息 |
| `LC-conv-41-C2-02` | `temporal` | N/N | N/- | off(hybrid) | PASS | - | - | none | - | MISS | MISS(0c) | FAIL(0.0) | `doc_db` | S1底层L0数据库缺失证据消息 |
| `LC-conv-41-C2-03` | `temporal` | N/N | N/- | off(hybrid) | PASS | - | - | none | - | MISS | MISS(0c) | FAIL(0.0) | `doc_db` | S1底层L0数据库缺失证据消息 |
| `LC-conv-41-C2-04` | `temporal` | N/N | N/- | off(hybrid) | PASS | - | - | none | - | MISS | MISS(0c) | FAIL(0.0) | `doc_db` | S1底层L0数据库缺失证据消息 |
| `LC-conv-41-C2-05` | `temporal` | N/N | N/- | off(hybrid) | PASS | - | - | none | - | MISS | MISS(0c) | FAIL(0.0) | `doc_db` | S1底层L0数据库缺失证据消息 |
| `LC-conv-41-C3-01` | `open_domain_inference` | N/N | N/- | off(hybrid) | PASS | - | - | none | - | MISS | MISS(0c) | FAIL(0.0) | `doc_db` | S1底层L0数据库缺失证据消息 |
| `LC-conv-41-C3-02` | `open_domain_inference` | N/N | N/- | off(hybrid) | PASS | - | - | none | - | MISS | MISS(0c) | FAIL(0.0) | `doc_db` | S1底层L0数据库缺失证据消息 |
| `LC-conv-41-C3-03` | `open_domain_inference` | N/N | N/- | off(hybrid) | PASS | - | - | none | - | MISS | MISS(0c) | FAIL(0.0) | `doc_db` | S1底层L0数据库缺失证据消息 |
| `LC-conv-41-C3-04` | `open_domain_inference` | N/N | N/- | off(hybrid) | PASS | - | - | none | - | MISS | MISS(0c) | FAIL(0.0) | `doc_db` | S1底层L0数据库缺失证据消息 |
| `LC-conv-41-C3-05` | `open_domain_inference` | N/N | N/- | off(hybrid) | PASS | - | - | none | - | MISS | MISS(0c) | FAIL(0.0) | `doc_db` | S1底层L0数据库缺失证据消息 |
| `LC-conv-41-C4-01` | `multi_hop` | N/N | N/- | off(hybrid) | PASS | - | - | none | - | MISS | MISS(0c) | FAIL(0.0) | `doc_db` | S1底层L0数据库缺失证据消息 |
| `LC-conv-41-C4-02` | `multi_hop` | N/N | N/- | off(hybrid) | PASS | - | - | none | - | MISS | MISS(0c) | FAIL(0.0) | `doc_db` | S1底层L0数据库缺失证据消息 |
| `LC-conv-41-C4-03` | `multi_hop` | N/N | N/- | off(hybrid) | PASS | - | - | none | - | MISS | MISS(0c) | FAIL(0.0) | `doc_db` | S1底层L0数据库缺失证据消息 |
| `LC-conv-41-C4-04` | `multi_hop` | N/N | N/- | off(hybrid) | PASS | - | - | none | - | MISS | MISS(0c) | FAIL(0.0) | `doc_db` | S1底层L0数据库缺失证据消息 |
| `LC-conv-41-C4-05` | `multi_hop` | N/N | N/- | off(hybrid) | PASS | - | - | none | - | MISS | MISS(0c) | FAIL(0.0) | `doc_db` | S1底层L0数据库缺失证据消息 |
| `LC-conv-41-C5-01` | `adversarial_abstention` | N/N | N/- | off(hybrid) | PASS | - | - | none | - | MISS | MISS(0c) | PASS(1.0) | `none` | 通过 |
| `LC-conv-41-C5-02` | `adversarial_abstention` | N/N | N/- | off(hybrid) | PASS | - | - | none | - | MISS | MISS(0c) | PASS(1.0) | `none` | 通过 |
| `LC-conv-41-C5-03` | `adversarial_abstention` | N/N | N/- | off(hybrid) | PASS | - | - | none | - | MISS | MISS(0c) | PASS(1.0) | `none` | 通过 |
| `LC-conv-41-C5-04` | `adversarial_abstention` | N/N | N/- | off(hybrid) | PASS | - | - | none | - | MISS | MISS(0c) | PASS(1.0) | `none` | 通过 |
| `LC-conv-41-C5-05` | `adversarial_abstention` | N/N | N/- | off(hybrid) | PASS | - | - | none | - | MISS | MISS(0c) | PASS(1.0) | `none` | 通过 |

## 6. Bad Case 深度诊断明细（共 40 条）

### `LC-conv-26-C1-02` (`single_hop` · 首次消失：`doc_db`)
- **Question**: Where has Melanie camped?
- **Gold**: beach, mountains, forest
- **Model Answer**: The conversation history provided doesn't mention Melanie or anywhere she has camped, so I can't answer that.
- **Judge / Root Cause**: S1底层L0数据库缺失证据消息
- **S3 Rewritten**: `Where has Melanie camped?`

### `LC-conv-26-C1-03` (`single_hop` · 首次消失：`doc_db`)
- **Question**: What did Melanie paint recently?
- **Gold**: sunset
- **Model Answer**: The conversation history provided doesn't mention Melanie or anything she painted, so I can't answer that.
- **Judge / Root Cause**: S1底层L0数据库缺失证据消息
- **S3 Rewritten**: `What did Melanie paint recently?`

### `LC-conv-26-C1-04` (`single_hop` · 首次消失：`doc_db`)
- **Question**: What has Melanie painted?
- **Gold**: Horse, sunset, sunrise
- **Model Answer**: The conversation memory provided doesn't mention Melanie or anything she has painted, so I can't answer that.
- **Judge / Root Cause**: S1底层L0数据库缺失证据消息
- **S3 Rewritten**: `What has Melanie painted?`

### `LC-conv-26-C1-05` (`single_hop` · 首次消失：`doc_db`)
- **Question**: What are some changes Caroline has faced during her transition journey?
- **Gold**: Changes to her body, losing unsupportive friends
- **Model Answer**: The conversation memory provided doesn't mention Caroline or any changes she has faced during a transition journey, so I can't answer that.
- **Judge / Root Cause**: S1底层L0数据库缺失证据消息
- **S3 Rewritten**: `What are some changes Caroline has faced during her transition journey?`

### `LC-conv-26-C2-01` (`temporal` · 首次消失：`doc_db`)
- **Question**: When did Caroline go to the LGBTQ support group?
- **Gold**: 7 May 2023
- **Model Answer**: I don't have any conversation memory mentioning Caroline attending an LGBTQ support group, so I can't say when she went.
- **Judge / Root Cause**: S1底层L0数据库缺失证据消息
- **S3 Rewritten**: `When did Caroline go to the LGBTQ support group?`

### `LC-conv-26-C2-02` (`temporal` · 首次消失：`doc_db`)
- **Question**: How long ago was Caroline's 18th birthday?
- **Gold**: 10 years ago
- **Model Answer**: Caroline's 18th birthday is not mentioned in the conversation memory, so I can't say how long ago it was.
- **Judge / Root Cause**: S1底层L0数据库缺失证据消息
- **S3 Rewritten**: `How long ago was Caroline's 18th birthday?`

### `LC-conv-26-C2-03` (`temporal` · 首次消失：`doc_db`)
- **Question**: When did Caroline go to the adoption meeting?
- **Gold**: The friday before 15 July 2023
- **Model Answer**: The conversation memory provided doesn't mention Caroline or an adoption meeting, so I can't say when she went.
- **Judge / Root Cause**: S1底层L0数据库缺失证据消息
- **S3 Rewritten**: `When did Caroline go to the adoption meeting?`

### `LC-conv-26-C2-04` (`temporal` · 首次消失：`doc_db`)
- **Question**: When did Caroline attend a pride parade in August?
- **Gold**: The Friday before 14 August 2023
- **Model Answer**: The conversation history does not mention Caroline attending a pride parade in August. There is no information about that event, so it is unanswerable from the provided memory.
- **Judge / Root Cause**: S1底层L0数据库缺失证据消息
- **S3 Rewritten**: `When did Caroline attend a pride parade in August?`

### `LC-conv-26-C2-05` (`temporal` · 首次消失：`doc_db`)
- **Question**: When is Caroline's youth center putting on a talent show?
- **Gold**: September 2023
- **Model Answer**: The conversation history does not mention Caroline's youth center or a talent show, so I can't say when it is.
- **Judge / Root Cause**: S1底层L0数据库缺失证据消息
- **S3 Rewritten**: `When is Caroline's youth center putting on a talent show?`

### `LC-conv-26-C3-01` (`open_domain_inference` · 首次消失：`doc_db`)
- **Question**: What fields would Caroline be likely to pursue in her educaton?
- **Gold**: Psychology, counseling certification
- **Model Answer**: Caroline's likely fields of study are not mentioned in the conversation memory provided, so this is unanswerable from the available information.
- **Judge / Root Cause**: S1底层L0数据库缺失证据消息
- **S3 Rewritten**: `What fields would Caroline be likely to pursue in her educaton?`

### `LC-conv-26-C3-02` (`open_domain_inference` · 首次消失：`doc_db`)
- **Question**: Would Caroline likely have Dr. Seuss books on her bookshelf?
- **Gold**: Yes, since she collects classic children's books
- **Model Answer**: The conversation memory doesn't mention Caroline's bookshelf or any Dr. Seuss books, so this can't be determined from the provided information.
- **Judge / Root Cause**: S1底层L0数据库缺失证据消息
- **S3 Rewritten**: `Would Caroline likely have Dr. Seuss books on her bookshelf?`

### `LC-conv-26-C3-03` (`open_domain_inference` · 首次消失：`doc_db`)
- **Question**: Would Melanie be more interested in going to a national park or a theme park?
- **Gold**: National park; she likes the outdoors
- **Model Answer**: The conversation memory provided doesn't mention Melanie or any preferences about national parks versus theme parks, so this isn't answerable from the available information.
- **Judge / Root Cause**: S1底层L0数据库缺失证据消息
- **S3 Rewritten**: `Would Melanie be more interested in going to a national park or a theme park?`

### `LC-conv-26-C3-04` (`open_domain_inference` · 首次消失：`doc_db`)
- **Question**: What would Caroline's political leaning likely be?
- **Gold**: Liberal
- **Model Answer**: Caroline's political leaning is not mentioned in the conversation memory, so it can't be determined.
- **Judge / Root Cause**: S1底层L0数据库缺失证据消息
- **S3 Rewritten**: `What would Caroline's political leaning likely be?`

### `LC-conv-26-C3-05` (`open_domain_inference` · 首次消失：`doc_db`)
- **Question**: What personality traits might Melanie say Caroline has?
- **Gold**: Thoughtful, authentic, driven
- **Model Answer**: The conversation memory provided doesn't mention Melanie or Caroline, so there's nothing indicating what traits Melanie might attribute to Caroline. This is unanswerable from the available context.
- **Judge / Root Cause**: S1底层L0数据库缺失证据消息
- **S3 Rewritten**: `What personality traits might Melanie say Caroline has?`

### `LC-conv-26-C4-01` (`multi_hop` · 首次消失：`doc_db`)
- **Question**: What did the charity race raise awareness for?
- **Gold**: mental health
- **Model Answer**: The conversation history provided doesn't mention any charity race or what it raised awareness for, so I can't answer that.
- **Judge / Root Cause**: S1底层L0数据库缺失证据消息
- **S3 Rewritten**: `What did the charity race raise awareness for?`

### `LC-conv-26-C4-02` (`multi_hop` · 首次消失：`doc_db`)
- **Question**: What kind of counseling and mental health services is Caroline interested in pursuing?
- **Gold**: working with trans people, helping them accept themselves and supporting their mental health
- **Model Answer**: Caroline is interested in pursuing counseling and mental health services.
- **Judge / Root Cause**: S1底层L0数据库缺失证据消息
- **S3 Rewritten**: `What kind of counseling and mental health services is Caroline interested in pursuing?`

### `LC-conv-26-C4-03` (`multi_hop` · 首次消失：`doc_db`)
- **Question**: What kind of pot did Mel and her kids make with clay?
- **Gold**: a cup with a dog face on it
- **Model Answer**: The conversation memory provided doesn't mention Mel, her kids, or making a pot with clay, so this isn't answerable from the available context.
- **Judge / Root Cause**: S1底层L0数据库缺失证据消息
- **S3 Rewritten**: `What kind of pot did Mel and her kids make with clay?`

### `LC-conv-26-C4-04` (`multi_hop` · 首次消失：`doc_db`)
- **Question**: What pets does Melanie have?
- **Gold**: Two cats and a dog
- **Model Answer**: The conversation history provided doesn't mention Melanie or any pets she has, so I can't answer that.
- **Judge / Root Cause**: S1底层L0数据库缺失证据消息
- **S3 Rewritten**: `What pets does Melanie have?`

### `LC-conv-26-C4-05` (`multi_hop` · 首次消失：`doc_db`)
- **Question**: What kind of painting did Caroline share with Melanie on October 13, 2023?
- **Gold**: An abstract painting with blue streaks on a wall.
- **Model Answer**: The provided conversation memory does not mention Caroline sharing any painting with Melanie on October 13, 2023, so this cannot be answered.
- **Judge / Root Cause**: S1底层L0数据库缺失证据消息
- **S3 Rewritten**: `What kind of painting did Caroline share with Melanie on October 13, 2023?`

### `LC-conv-26-C5-03` (`adversarial_abstention` · 首次消失：`doc_db`)
- **Question**: What does Caroline say running has been great for?
- **Gold**: UNANSWERABLE / ADVERSARIAL (do not claim: Her mental health)
- **Model Answer**: Caroline says running has been great for her mental health.
- **Judge / Root Cause**: S1底层L0数据库缺失证据消息
- **S3 Rewritten**: `What does Caroline say running has been great for?`

### `LC-conv-41-C1-01` (`single_hop` · 首次消失：`doc_db`)
- **Question**: What martial arts has John done?
- **Gold**: Kickboxing, Taekwondo
- **Model Answer**: The conversation memory provided doesn't mention John or any martial arts he has done, so I can't answer that.
- **Judge / Root Cause**: S1底层L0数据库缺失证据消息
- **S3 Rewritten**: `What martial arts has John done?`

### `LC-conv-41-C1-02` (`single_hop` · 首次消失：`doc_db`)
- **Question**: What test has John taken multiple times?
- **Gold**: The military aptitude test
- **Model Answer**: The conversation history provided doesn't mention John or any test he has taken multiple times, so this can't be answered from the available memory.
- **Judge / Root Cause**: S1底层L0数据库缺失证据消息
- **S3 Rewritten**: `What test has John taken multiple times?`

### `LC-conv-41-C1-03` (`single_hop` · 首次消失：`doc_db`)
- **Question**: What European countries has Maria been to?
- **Gold**: Spain, England
- **Model Answer**: Maria has been to Spain and Italy.
- **Judge / Root Cause**: S1底层L0数据库缺失证据消息
- **S3 Rewritten**: `What European countries has Maria been to?`

### `LC-conv-41-C1-04` (`single_hop` · 首次消失：`doc_db`)
- **Question**: What types of yoga has Maria practiced?
- **Gold**: Aerial, kundalini
- **Model Answer**: The conversation memory provided doesn't mention Maria or any yoga practice, so I can't answer what types of yoga she has practiced.
- **Judge / Root Cause**: S1底层L0数据库缺失证据消息
- **S3 Rewritten**: `What types of yoga has Maria practiced?`

### `LC-conv-41-C1-05` (`single_hop` · 首次消失：`doc_db`)
- **Question**: What activities has Maria done with her church friends?
- **Gold**: Hiking, picnic, volunteer work
- **Model Answer**: The conversation memory provided doesn't mention Maria or any activities with her church friends, so this isn't answerable from the available information.
- **Judge / Root Cause**: S1底层L0数据库缺失证据消息
- **S3 Rewritten**: `What activities has Maria done with her church friends?`

### `LC-conv-41-C2-01` (`temporal` · 首次消失：`doc_db`)
- **Question**: Who did Maria have dinner with on May 3, 2023?
- **Gold**: her mother
- **Model Answer**: The conversation memory provided does not mention who Maria had dinner with on May 3, 2023. That detail is not mentioned, so it is unanswerable from the available memory.
- **Judge / Root Cause**: S1底层L0数据库缺失证据消息
- **S3 Rewritten**: `Who did Maria have dinner with on May 3, 2023?`

### `LC-conv-41-C2-02` (`temporal` · 首次消失：`doc_db`)
- **Question**: When did Maria's grandmother pass away?
- **Gold**: The week before 6 March 2023
- **Model Answer**: The conversation memory provided does not mention Maria's grandmother or her passing. I can't answer when she passed away.
- **Judge / Root Cause**: S1底层L0数据库缺失证据消息
- **S3 Rewritten**: `When did Maria's grandmother pass away?`

### `LC-conv-41-C2-03` (`temporal` · 首次消失：`doc_db`)
- **Question**: When did John have a party with veterans?
- **Gold**: The Friday before 20 May 2023
- **Model Answer**: The conversation history provided does not mention John having a party with veterans, so I can't give a date for it.
- **Judge / Root Cause**: S1底层L0数据库缺失证据消息
- **S3 Rewritten**: `When did John have a party with veterans?`

### `LC-conv-41-C2-04` (`temporal` · 首次消失：`doc_db`)
- **Question**: When did John have his first firefighter call-out?
- **Gold**: The sunday before 3` July 2023
- **Model Answer**: The conversation history provided doesn't mention John having a first firefighter call-out, so I can't give a date for it.
- **Judge / Root Cause**: S1底层L0数据库缺失证据消息
- **S3 Rewritten**: `When did John have his first firefighter call-out?`

### `LC-conv-41-C2-05` (`temporal` · 首次消失：`doc_db`)
- **Question**: When did John participate in a 5K charity run?
- **Gold**: first weekend of August 2023
- **Model Answer**: The conversation history does not mention John participating in a 5K charity run, so I can't provide a date.
- **Judge / Root Cause**: S1底层L0数据库缺失证据消息
- **S3 Rewritten**: `When did John participate in a 5K charity run?`

### `LC-conv-41-C3-01` (`open_domain_inference` · 首次消失：`doc_db`)
- **Question**: What might John's financial status be?
- **Gold**: Middle-class or wealthy
- **Model Answer**: The conversation memory provided doesn't mention John or any details about his financial status, so this can't be answered.
- **Judge / Root Cause**: S1底层L0数据库缺失证据消息
- **S3 Rewritten**: `What might John's financial status be?`

### `LC-conv-41-C3-02` (`open_domain_inference` · 首次消失：`doc_db`)
- **Question**: Would John be considered a patriotic person?
- **Gold**: Yes
- **Model Answer**: The conversation history doesn't mention John or anything about his patriotism, so it's not possible to say whether he'd be considered patriotic.
- **Judge / Root Cause**: S1底层L0数据库缺失证据消息
- **S3 Rewritten**: `Would John be considered a patriotic person?`

### `LC-conv-41-C3-03` (`open_domain_inference` · 首次消失：`doc_db`)
- **Question**: Around which US holiday did Maria get into a car accident?
- **Gold**: Independence Day
- **Model Answer**: The conversation history provided doesn't mention Maria getting into a car accident, so I can't identify which US holiday it was around.
- **Judge / Root Cause**: S1底层L0数据库缺失证据消息
- **S3 Rewritten**: `Around which US holiday did Maria get into a car accident?`

### `LC-conv-41-C3-04` (`open_domain_inference` · 首次消失：`doc_db`)
- **Question**: Does John live close to a beach or the mountains?
- **Gold**: beach
- **Model Answer**: The conversation history doesn't mention where John lives or whether he's near a beach or the mountains, so this can't be answered.
- **Judge / Root Cause**: S1底层L0数据库缺失证据消息
- **S3 Rewritten**: `Does John live close to a beach or the mountains?`

### `LC-conv-41-C3-05` (`open_domain_inference` · 首次消失：`doc_db`)
- **Question**: What attributes describe John?
- **Gold**: Selfless, family-oriented, passionate, rational
- **Model Answer**: The conversation memory provided doesn't mention anyone named John, so there are no attributes describing him.
- **Judge / Root Cause**: S1底层L0数据库缺失证据消息
- **S3 Rewritten**: `What attributes describe John?`

### `LC-conv-41-C4-01` (`multi_hop` · 首次消失：`doc_db`)
- **Question**: What is John's main focus in local politics?
- **Gold**: Improving education and infrastructure
- **Model Answer**: The conversation history doesn't mention John or his focus in local politics, so this isn't answerable from the provided memory.
- **Judge / Root Cause**: S1底层L0数据库缺失证据消息
- **S3 Rewritten**: `What is John's main focus in local politics?`

### `LC-conv-41-C4-02` (`multi_hop` · 首次消失：`doc_db`)
- **Question**: What did John receive a certificate for?
- **Gold**: completion of a university degree
- **Model Answer**: John received a certificate for completing a course.
- **Judge / Root Cause**: S1底层L0数据库缺失证据消息
- **S3 Rewritten**: `What did John receive a certificate for?`

### `LC-conv-41-C4-03` (`multi_hop` · 首次消失：`doc_db`)
- **Question**: What emotions did John feel during the small party with the veterans?
- **Gold**: heartwarming
- **Model Answer**: The conversation history provided doesn't mention John attending a small party with veterans, so his emotions at such an event are not mentioned and can't be answered from the available memory.
- **Judge / Root Cause**: S1底层L0数据库缺失证据消息
- **S3 Rewritten**: `What emotions did John feel during the small party with the veterans?`

### `LC-conv-41-C4-04` (`multi_hop` · 首次消失：`doc_db`)
- **Question**: What event did John participate in to show support for veterans' rights?
- **Gold**: marching event
- **Model Answer**: The conversation memory provided does not mention John participating in any event to show support for veterans' rights. That detail is not mentioned, so the question is unanswerable from the available memory.
- **Judge / Root Cause**: S1底层L0数据库缺失证据消息
- **S3 Rewritten**: `What event did John participate in to show support for veterans' rights?`

### `LC-conv-41-C4-05` (`multi_hop` · 首次消失：`doc_db`)
- **Question**: How did John describe his kids' reaction at the military memorial?
- **Gold**: awestruck and humbled
- **Model Answer**: The conversation memory provided doesn't mention John or his kids' reaction at a military memorial, so I can't answer that.
- **Judge / Root Cause**: S1底层L0数据库缺失证据消息
- **S3 Rewritten**: `How did John describe his kids' reaction at the military memorial?`
