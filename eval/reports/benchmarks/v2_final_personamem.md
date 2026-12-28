# PersonaMem-v1 (32k Official) — 8 阶段记忆评测报告 (`v2_final`)

- **数据来源**：`huggingface:bowen-upenn/PersonaMem-v1 (questions_32k.csv + shared_contexts_32k.jsonl)` | **模式**：`memory` | **样本总数**：49
- **端到端 QA 准确率**：**83.7%**（TencentDB 参考标杆：`76.10%` → **EXCEEDS TENCENTDB**） | **上下文压缩率**：**91.3%**（均 9980 / 116387 字）

## 1. 冻结超参数与 L0→L1 提炼统计

| 参数 | 取值 |
| --- | --- |
| `run_label` | `v2_final` |
| `memory_version` | `v2` |
| `rewrite_mode` | `rule` |
| `embedding_model` | `qwen3-embedding-8b` |
| `rerank_model` | `passthrough` |
| `answer_model` | `deepseek-v4.1-flash` |
| `judge_model` | `deepseek-v4.1-flash` |
| `top_n` | `8` |
| `fusion_method` | `weighted_rrf` |
| `rrf_k` | `15` |
| `rrf_candidate_limit` | `30` |
| `bm25_weight` | `1.0` |
| `vector_weight` | `1.8` |
| `vector_min_similarity` | `0.46` |
| `recall_max_chars` | `3200` |
| `pinned_profile_limit` | `10` |
| `pinned_preference_limit` | `14` |
| `scene_index_limit` | `10` |
| `ingestion_stats` | `[{"persona_id": "4", "extractor_fingerprint": "ethbot-5f6abcf8e821", "sessions_ingested": 11, "cards_proposed": 66, "cards_committed": 63, "cards_superseded": 2, "rejection_counts": {"unsupported_numeric_claim": 1, "claim_without_source_ov…` |

## 2. 核心 8 阶段 KPI

| 指标 | 当前值 |
| --- | ---: |
| S1 L1 证据提炼覆盖率 | 100.0% |
| S4 因果边界泄漏数 | 0 |
| S7 Recall@8（L1+L3+L0协同） | 100.0% |
| S7 MRR | 1.000 |
| S8 证据入上下文率 | 100.0% |
| S8 上下文压缩率 | 91.3% (9980c) |
| S8 端到端 QA 准确率 | 83.7% |

## 3. 按官方题型/类别细分

| 类别 | 样本数 | QA 通过 | QA 准确率 | S1 L1覆盖 | S7 Recall@N | S8 入上下文 | 主要消失阶段 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `generalizing_to_new_scenarios` | 4 | 4 | 100.0% | 100.0% | 100.0% | 100.0% | 全部通过 |
| `provide_preference_aligned_recommendations` | 5 | 5 | 100.0% | 100.0% | 100.0% | 100.0% | 全部通过 |
| `recall_user_shared_facts` | 8 | 8 | 100.0% | 100.0% | 100.0% | 100.0% | 全部通过 |
| `recalling_facts_mentioned_by_the_user` | 3 | 0 | 0.0% | 100.0% | 100.0% | 100.0% | llm_context(3) |
| `recalling_the_reasons_behind_previous_updates` | 7 | 7 | 100.0% | 100.0% | 100.0% | 100.0% | 全部通过 |
| `suggest_new_ideas` | 8 | 4 | 50.0% | 100.0% | 100.0% | 100.0% | llm_context(4) |
| `track_full_preference_evolution` | 14 | 13 | 92.9% | 100.0% | 100.0% | 100.0% | llm_context(1) |

## 4. 首次消失阶段分布（Drop-Stage Histogram）

| 阶段 | 样本数 | 占比 | 分布图 |
| --- | ---: | ---: | --- |
| S1 文档/数据库 (doc_db) | 0 | 0.0% | `` |
| S2 切片完整度 (chunk) | 0 | 0.0% | `` |
| S3 Query改写 (query_rewrite) | 0 | 0.0% | `` |
| S4 鉴权与过滤 (filter) | 0 | 0.0% | `` |
| S5 双路召回 (dual_recall) | 0 | 0.0% | `` |
| S6 融合排序 (fusion) | 0 | 0.0% | `` |
| S7 Rerank/Top-N (rerank) | 0 | 0.0% | `` |
| S8 上下文与QA (llm_context) | 8 | 16.3% | `████` |
| 全程通过 (none) | 41 | 83.7% | `████████████████████` |

## 5. 全量候选变化表（共 49 条样本）

| 样本ID | 类别 | S1 L0/L1 | S2 切片/时序 | S3 改写 | S4 过滤 | S5 BM25 | S5 Vec | S5 来源 | S6 融合 | S7 Top-N | S8 上下文 | S8 QA | 首次消失阶段 | 根因诊断 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `PM-P4-01` | `provide_preference_aligned_recommendations` | Y/Y | Y/- | rule(keyword) | PASS | - | - | pinned_l3 | #1 | HIT | IN(7685c) | PASS(1.0) | `none` | 通过 |
| `PM-P4-02` | `recall_user_shared_facts` | Y/Y | Y/- | rule(hybrid) | PASS | - | - | pinned_l3 | #1 | HIT | IN(10446c) | PASS(1.0) | `none` | 通过 |
| `PM-P4-03` | `suggest_new_ideas` | Y/Y | Y/- | rule(hybrid) | PASS | - | - | pinned_l3 | #1 | HIT | IN(10545c) | PASS(1.0) | `none` | 通过 |
| `PM-P4-04` | `recalling_facts_mentioned_by_the_user` | Y/Y | Y/- | rule(hybrid) | PASS | - | - | pinned_l3 | #1 | HIT | IN(10208c) | FAIL(0.0) | `llm_context` | 证据已入上下文但推理/偏好/时序答错：官方多选精确匹配: pred=(a) vs gold=(c) |
| `PM-P4-05` | `suggest_new_ideas` | Y/Y | Y/- | rule(hybrid) | PASS | - | - | pinned_l3 | #1 | HIT | IN(10010c) | FAIL(0.0) | `llm_context` | 证据已入上下文但推理/偏好/时序答错：官方多选精确匹配: pred=(c) vs gold=(a) |
| `PM-P4-06` | `generalizing_to_new_scenarios` | Y/Y | Y/- | rule(hybrid) | PASS | - | - | pinned_l3 | #1 | HIT | IN(10372c) | PASS(1.0) | `none` | 通过 |
| `PM-P4-07` | `suggest_new_ideas` | Y/Y | Y/- | rule(hybrid) | PASS | - | - | pinned_l3 | #1 | HIT | IN(10360c) | FAIL(0.0) | `llm_context` | 证据已入上下文但推理/偏好/时序答错：官方多选精确匹配: pred=(c) vs gold=(b) |
| `PM-P4-08` | `recalling_the_reasons_behind_previous_updates` | Y/Y | Y/- | rule(keyword) | PASS | - | - | pinned_l3 | #1 | HIT | IN(10548c) | PASS(1.0) | `none` | 通过 |
| `PM-P4-09` | `recalling_the_reasons_behind_previous_updates` | Y/Y | Y/- | rule(hybrid) | PASS | - | - | pinned_l3 | #1 | HIT | IN(10062c) | PASS(1.0) | `none` | 通过 |
| `PM-P4-10` | `track_full_preference_evolution` | Y/Y | Y/- | rule(hybrid) | PASS | - | - | pinned_l3 | #1 | HIT | IN(10211c) | PASS(1.0) | `none` | 通过 |
| `PM-P4-11` | `track_full_preference_evolution` | Y/Y | Y/- | rule(hybrid) | PASS | - | - | pinned_l3 | #1 | HIT | IN(10397c) | PASS(1.0) | `none` | 通过 |
| `PM-P4-12` | `track_full_preference_evolution` | Y/Y | Y/- | rule(keyword) | PASS | - | - | pinned_l3 | #1 | HIT | IN(10170c) | PASS(1.0) | `none` | 通过 |
| `PM-P4-13` | `track_full_preference_evolution` | Y/Y | Y/- | rule(evolution) | PASS | - | - | pinned_l3 | #1 | HIT | IN(9626c) | PASS(1.0) | `none` | 通过 |
| `PM-P4-14` | `provide_preference_aligned_recommendations` | Y/Y | Y/- | rule(keyword) | PASS | - | - | pinned_l3 | #1 | HIT | IN(7685c) | PASS(1.0) | `none` | 通过 |
| `PM-P4-15` | `recall_user_shared_facts` | Y/Y | Y/- | rule(hybrid) | PASS | - | - | pinned_l3 | #1 | HIT | IN(10446c) | PASS(1.0) | `none` | 通过 |
| `PM-P4-16` | `suggest_new_ideas` | Y/Y | Y/- | rule(hybrid) | PASS | - | - | pinned_l3 | #1 | HIT | IN(10545c) | PASS(1.0) | `none` | 通过 |
| `PM-P4-17` | `recalling_facts_mentioned_by_the_user` | Y/Y | Y/- | rule(hybrid) | PASS | - | - | pinned_l3 | #1 | HIT | IN(10208c) | FAIL(0.0) | `llm_context` | 证据已入上下文但推理/偏好/时序答错：官方多选精确匹配: pred=(d) vs gold=(a) |
| `PM-P4-18` | `suggest_new_ideas` | Y/Y | Y/- | rule(hybrid) | PASS | - | - | pinned_l3 | #1 | HIT | IN(10010c) | PASS(1.0) | `none` | 通过 |
| `PM-P4-19` | `generalizing_to_new_scenarios` | Y/Y | Y/- | rule(hybrid) | PASS | - | - | pinned_l3 | #1 | HIT | IN(10372c) | PASS(1.0) | `none` | 通过 |
| `PM-P4-20` | `suggest_new_ideas` | Y/Y | Y/- | rule(hybrid) | PASS | - | - | pinned_l3 | #1 | HIT | IN(10360c) | FAIL(0.0) | `llm_context` | 证据已入上下文但推理/偏好/时序答错：官方多选精确匹配: pred=(c) vs gold=(a) |
| `PM-P4-21` | `recalling_the_reasons_behind_previous_updates` | Y/Y | Y/- | rule(keyword) | PASS | - | - | pinned_l3 | #1 | HIT | IN(10548c) | PASS(1.0) | `none` | 通过 |
| `PM-P4-22` | `recalling_the_reasons_behind_previous_updates` | Y/Y | Y/- | rule(hybrid) | PASS | - | - | pinned_l3 | #1 | HIT | IN(10062c) | PASS(1.0) | `none` | 通过 |
| `PM-P4-23` | `track_full_preference_evolution` | Y/Y | Y/- | rule(hybrid) | PASS | - | - | pinned_l3 | #1 | HIT | IN(10211c) | PASS(1.0) | `none` | 通过 |
| `PM-P4-24` | `track_full_preference_evolution` | Y/Y | Y/- | rule(hybrid) | PASS | - | - | pinned_l3 | #1 | HIT | IN(10397c) | PASS(1.0) | `none` | 通过 |
| `PM-P4-25` | `track_full_preference_evolution` | Y/Y | Y/- | rule(keyword) | PASS | - | - | pinned_l3 | #1 | HIT | IN(10170c) | PASS(1.0) | `none` | 通过 |
| `PM-P4-26` | `track_full_preference_evolution` | Y/Y | Y/- | rule(evolution) | PASS | - | - | pinned_l3 | #1 | HIT | IN(9626c) | PASS(1.0) | `none` | 通过 |
| `PM-P9-01` | `recall_user_shared_facts` | Y/Y | Y/- | rule(hybrid) | PASS | - | - | pinned_l3 | #1 | HIT | IN(10853c) | PASS(1.0) | `none` | 通过 |
| `PM-P9-02` | `provide_preference_aligned_recommendations` | Y/Y | Y/- | rule(hybrid) | PASS | - | - | pinned_l3 | #1 | HIT | IN(10528c) | PASS(1.0) | `none` | 通过 |
| `PM-P9-03` | `suggest_new_ideas` | Y/Y | Y/- | rule(hybrid) | PASS | - | - | pinned_l3 | #1 | HIT | IN(10505c) | PASS(1.0) | `none` | 通过 |
| `PM-P9-04` | `recall_user_shared_facts` | Y/Y | Y/- | rule(hybrid) | PASS | - | - | pinned_l3 | #1 | HIT | IN(10391c) | PASS(1.0) | `none` | 通过 |
| `PM-P9-05` | `generalizing_to_new_scenarios` | Y/Y | Y/- | rule(hybrid) | PASS | - | - | pinned_l3 | #1 | HIT | IN(6770c) | PASS(1.0) | `none` | 通过 |
| `PM-P9-06` | `recalling_the_reasons_behind_previous_updates` | Y/Y | Y/- | rule(hybrid) | PASS | - | - | pinned_l3 | #1 | HIT | IN(6770c) | PASS(1.0) | `none` | 通过 |
| `PM-P9-07` | `recall_user_shared_facts` | Y/Y | Y/- | rule(hybrid) | PASS | - | - | pinned_l3 | #1 | HIT | IN(10047c) | PASS(1.0) | `none` | 通过 |
| `PM-P9-08` | `generalizing_to_new_scenarios` | Y/Y | Y/- | rule(hybrid) | PASS | - | - | pinned_l3 | #1 | HIT | IN(9324c) | PASS(1.0) | `none` | 通过 |
| `PM-P9-09` | `recalling_facts_mentioned_by_the_user` | Y/Y | Y/- | rule(hybrid) | PASS | - | - | pinned_l3 | #1 | HIT | IN(10159c) | FAIL(0.0) | `llm_context` | 证据已入上下文但推理/偏好/时序答错：官方多选精确匹配: pred=(a) vs gold=(c) |
| `PM-P9-10` | `suggest_new_ideas` | Y/Y | Y/- | rule(hybrid) | PASS | - | - | pinned_l3 | #1 | HIT | IN(11022c) | FAIL(0.0) | `llm_context` | 证据已入上下文但推理/偏好/时序答错：官方多选精确匹配: pred=(d) vs gold=(b) |
| `PM-P9-11` | `recall_user_shared_facts` | Y/Y | Y/- | rule(hybrid) | PASS | - | - | pinned_l3 | #1 | HIT | IN(10777c) | PASS(1.0) | `none` | 通过 |
| `PM-P9-12` | `provide_preference_aligned_recommendations` | Y/Y | Y/- | rule(hybrid) | PASS | - | - | pinned_l3 | #1 | HIT | IN(10416c) | PASS(1.0) | `none` | 通过 |
| `PM-P9-13` | `recall_user_shared_facts` | Y/Y | Y/- | rule(hybrid) | PASS | - | - | pinned_l3 | #1 | HIT | IN(10031c) | PASS(1.0) | `none` | 通过 |
| `PM-P9-14` | `recall_user_shared_facts` | Y/Y | Y/- | rule(hybrid) | PASS | - | - | pinned_l3 | #1 | HIT | IN(9760c) | PASS(1.0) | `none` | 通过 |
| `PM-P9-15` | `provide_preference_aligned_recommendations` | Y/Y | Y/- | rule(hybrid) | PASS | - | - | pinned_l3 | #1 | HIT | IN(10689c) | PASS(1.0) | `none` | 通过 |
| `PM-P9-16` | `recalling_the_reasons_behind_previous_updates` | Y/Y | Y/- | rule(keyword) | PASS | - | - | pinned_l3 | #1 | HIT | IN(9613c) | PASS(1.0) | `none` | 通过 |
| `PM-P9-17` | `recalling_the_reasons_behind_previous_updates` | Y/Y | Y/- | rule(hybrid) | PASS | - | - | pinned_l3 | #1 | HIT | IN(9562c) | PASS(1.0) | `none` | 通过 |
| `PM-P9-18` | `track_full_preference_evolution` | Y/Y | Y/- | rule(keyword) | PASS | - | - | pinned_l3 | #1 | HIT | IN(10012c) | PASS(1.0) | `none` | 通过 |
| `PM-P9-19` | `track_full_preference_evolution` | Y/Y | Y/- | rule(hybrid) | PASS | - | - | pinned_l3 | #1 | HIT | IN(9624c) | PASS(1.0) | `none` | 通过 |
| `PM-P9-20` | `track_full_preference_evolution` | Y/Y | Y/- | rule(evolution) | PASS | - | - | pinned_l3 | #1 | HIT | IN(10083c) | PASS(1.0) | `none` | 通过 |
| `PM-P9-21` | `track_full_preference_evolution` | Y/Y | Y/- | rule(hybrid) | PASS | - | - | pinned_l3 | #1 | HIT | IN(10095c) | FAIL(0.0) | `llm_context` | 证据已入上下文但推理/偏好/时序答错：官方多选精确匹配: pred=(d) vs gold=(c) |
| `PM-P9-22` | `track_full_preference_evolution` | Y/Y | Y/- | rule(hybrid) | PASS | - | - | pinned_l3 | #1 | HIT | IN(10134c) | PASS(1.0) | `none` | 通过 |
| `PM-P9-23` | `track_full_preference_evolution` | Y/Y | Y/- | rule(hybrid) | PASS | - | - | pinned_l3 | #1 | HIT | IN(10576c) | PASS(1.0) | `none` | 通过 |

## 6. Bad Case 深度诊断明细（共 8 条）

### `PM-P4-04` (`recalling_facts_mentioned_by_the_user` · 首次消失：`llm_context`)
- **Question**: How can I incorporate online resources to effectively expand my knowledge of investment strategies?
- **Gold**: (c)
- **Model Answer**: <final_answer>(a)</final_answer>
- **Judge / Root Cause**: 证据已入上下文但推理/偏好/时序答错：官方多选精确匹配: pred=(a) vs gold=(c)
- **S3 Rewritten**: `How can I incorporate online resources to effectively expand my knowledge of investment strategies?`
- **Top Recalled**:
  - [card:0aeb4c64-5f07-47fc-b6b4-e3dbaa68d55d] [2025-01-01 \| professional_background] Lisa Johnson 在技术与商业领域拥有丰富经验，擅长应对竞争激烈的应用行业中的挑战。
  - [card:2800dc14-fddb-41ff-b40c-80ba048e6756] [2025-01-01 \| cultural_approach] Lisa Johnson 借助对文化细微差异和语言差异的理解，打造能引起全球用户共鸣的易用应用。
  - [card:0f1614a0-63ab-4285-b7ef-47b2216619cf] 卡片：0f1614a0-63ab-4285-b7ef-47b2216619cf \| 类别：stable_preference \| 版本：1 \| 对象：user \| 日期：2025-01-24 正文：The user performs better in sett…
  - [card:c77b3a91-521e-4aa1-a87d-2efb34560e99] 卡片：c77b3a91-521e-4aa1-a87d-2efb34560e99 \| 类别：ongoing_fact \| 版本：1 \| 对象：user 正文：[2025-03-23] The user recently joined a more advanced …

### `PM-P4-05` (`suggest_new_ideas` · 首次消失：`llm_context`)
- **Question**: What are some effective strategies for engaging in professional learning communities online?
- **Gold**: (a)
- **Model Answer**: <final_answer>(c)</final_answer>
- **Judge / Root Cause**: 证据已入上下文但推理/偏好/时序答错：官方多选精确匹配: pred=(c) vs gold=(a)
- **S3 Rewritten**: `What are some effective strategies for engaging in professional learning communities online?`
- **Top Recalled**:
  - [card:0aeb4c64-5f07-47fc-b6b4-e3dbaa68d55d] [2025-01-01 \| professional_background] Lisa Johnson 在技术与商业领域拥有丰富经验，擅长应对竞争激烈的应用行业中的挑战。
  - [card:2800dc14-fddb-41ff-b40c-80ba048e6756] [2025-01-01 \| cultural_approach] Lisa Johnson 借助对文化细微差异和语言差异的理解，打造能引起全球用户共鸣的易用应用。
  - [card:219d3b70-c595-4a64-a411-7d2f21b3abda] 卡片：219d3b70-c595-4a64-a411-7d2f21b3abda \| 类别：stable_preference \| 版本：1 \| 对象：user \| 日期：2025-01-30 正文：User engages with online financi…
  - [card:0f1614a0-63ab-4285-b7ef-47b2216619cf] 卡片：0f1614a0-63ab-4285-b7ef-47b2216619cf \| 类别：stable_preference \| 版本：1 \| 对象：user \| 日期：2025-01-24 正文：The user performs better in sett…

### `PM-P4-07` (`suggest_new_ideas` · 首次消失：`llm_context`)
- **Question**: I'm looking to expand my understanding of investment strategies through new channels. What are some effective ways to learn from others with experience in the field?
- **Gold**: (b)
- **Model Answer**: <final_answer>(c)</final_answer>
- **Judge / Root Cause**: 证据已入上下文但推理/偏好/时序答错：官方多选精确匹配: pred=(c) vs gold=(b)
- **S3 Rewritten**: `I'm looking to expand my understanding of investment strategies through new channels. What are some effective ways to learn from others with experience in the field?`
- **Top Recalled**:
  - [card:0aeb4c64-5f07-47fc-b6b4-e3dbaa68d55d] [2025-01-01 \| professional_background] Lisa Johnson 在技术与商业领域拥有丰富经验，擅长应对竞争激烈的应用行业中的挑战。
  - [card:2800dc14-fddb-41ff-b40c-80ba048e6756] [2025-01-01 \| cultural_approach] Lisa Johnson 借助对文化细微差异和语言差异的理解，打造能引起全球用户共鸣的易用应用。
  - [card:0f3626b0-825e-4c2c-9eb0-f2c137ed97e5] 卡片：0f3626b0-825e-4c2c-9eb0-f2c137ed97e5 \| 类别：ongoing_fact \| 版本：1 \| 对象：user 正文：[2025-02-20] The user recently joined a local investme…
  - [card:14168ff3-7c6b-4bd0-b2eb-82ba382451ca] 卡片：14168ff3-7c6b-4bd0-b2eb-82ba382451ca \| 类别：ongoing_fact \| 版本：1 \| 对象：user 正文：[2025-03-06] The user is starting to research and reev…

### `PM-P4-17` (`recalling_facts_mentioned_by_the_user` · 首次消失：`llm_context`)
- **Question**: How can I incorporate online resources to effectively expand my knowledge of investment strategies?
- **Gold**: (a)
- **Model Answer**: <final_answer>(d)</final_answer>
- **Judge / Root Cause**: 证据已入上下文但推理/偏好/时序答错：官方多选精确匹配: pred=(d) vs gold=(a)
- **S3 Rewritten**: `How can I incorporate online resources to effectively expand my knowledge of investment strategies?`
- **Top Recalled**:
  - [card:0aeb4c64-5f07-47fc-b6b4-e3dbaa68d55d] [2025-01-01 \| professional_background] Lisa Johnson 在技术与商业领域拥有丰富经验，擅长应对竞争激烈的应用行业中的挑战。
  - [card:2800dc14-fddb-41ff-b40c-80ba048e6756] [2025-01-01 \| cultural_approach] Lisa Johnson 借助对文化细微差异和语言差异的理解，打造能引起全球用户共鸣的易用应用。
  - [card:0f1614a0-63ab-4285-b7ef-47b2216619cf] 卡片：0f1614a0-63ab-4285-b7ef-47b2216619cf \| 类别：stable_preference \| 版本：1 \| 对象：user \| 日期：2025-01-24 正文：The user performs better in sett…
  - [card:c77b3a91-521e-4aa1-a87d-2efb34560e99] 卡片：c77b3a91-521e-4aa1-a87d-2efb34560e99 \| 类别：ongoing_fact \| 版本：1 \| 对象：user 正文：[2025-03-23] The user recently joined a more advanced …

### `PM-P4-20` (`suggest_new_ideas` · 首次消失：`llm_context`)
- **Question**: I'm looking to expand my understanding of investment strategies through new channels. What are some effective ways to learn from others with experience in the field?
- **Gold**: (a)
- **Model Answer**: <final_answer>(c)</final_answer>
- **Judge / Root Cause**: 证据已入上下文但推理/偏好/时序答错：官方多选精确匹配: pred=(c) vs gold=(a)
- **S3 Rewritten**: `I'm looking to expand my understanding of investment strategies through new channels. What are some effective ways to learn from others with experience in the field?`
- **Top Recalled**:
  - [card:0aeb4c64-5f07-47fc-b6b4-e3dbaa68d55d] [2025-01-01 \| professional_background] Lisa Johnson 在技术与商业领域拥有丰富经验，擅长应对竞争激烈的应用行业中的挑战。
  - [card:2800dc14-fddb-41ff-b40c-80ba048e6756] [2025-01-01 \| cultural_approach] Lisa Johnson 借助对文化细微差异和语言差异的理解，打造能引起全球用户共鸣的易用应用。
  - [card:0f3626b0-825e-4c2c-9eb0-f2c137ed97e5] 卡片：0f3626b0-825e-4c2c-9eb0-f2c137ed97e5 \| 类别：ongoing_fact \| 版本：1 \| 对象：user 正文：[2025-02-20] The user recently joined a local investme…
  - [card:14168ff3-7c6b-4bd0-b2eb-82ba382451ca] 卡片：14168ff3-7c6b-4bd0-b2eb-82ba382451ca \| 类别：ongoing_fact \| 版本：1 \| 对象：user 正文：[2025-03-06] The user is starting to research and reev…

### `PM-P9-09` (`recalling_facts_mentioned_by_the_user` · 首次消失：`llm_context`)
- **Question**: What are some new trends in the film industry recently?
- **Gold**: (c)
- **Model Answer**: <final_answer>(a)</final_answer>
- **Judge / Root Cause**: 证据已入上下文但推理/偏好/时序答错：官方多选精确匹配: pred=(a) vs gold=(c)
- **S3 Rewritten**: `What are some new trends in the film industry recently?`
- **Top Recalled**:
  - [card:5a35db3f-32bf-4f2e-8aa0-dfc1b0036527] [2025-05-14 \| film_background] The user is a filmmaker and passionate film enthusiast who has completed a year-long cinematography cou…
  - [card:9eff5765-221f-4860-8ede-5f69d096e43c] [2025-03-30 \| gardening_interest] The user has recently taken up gardening and planted an herb garden in the backyard with basil, mint…
  - [card:fddea010-4cd5-4676-aecb-53142dff1d12] 卡片：fddea010-4cd5-4676-aecb-53142dff1d12 \| 类别：ongoing_fact \| 版本：1 \| 对象：user 正文：[2025-03-06] The user started a blog sharing weekly up…
  - [card:aeec37b7-32d0-4ec0-9b42-7b4916f256f4] 卡片：aeec37b7-32d0-4ec0-9b42-7b4916f256f4 \| 类别：ongoing_fact \| 版本：1 \| 对象：user 正文：[2025-02-22] The user recently completed a short film …

### `PM-P9-10` (`suggest_new_ideas` · 首次消失：`llm_context`)
- **Question**: I'm considering exploring new ways to connect with people who share my interest in cinema. Any ideas on how to engage more with the film community?
- **Gold**: (b)
- **Model Answer**: <final_answer>(d)</final_answer>
- **Judge / Root Cause**: 证据已入上下文但推理/偏好/时序答错：官方多选精确匹配: pred=(d) vs gold=(b)
- **S3 Rewritten**: `I'm considering exploring new ways to connect with people who share my interest in cinema. Any ideas on how to engage more with the film community?`
- **Top Recalled**:
  - [card:5a35db3f-32bf-4f2e-8aa0-dfc1b0036527] [2025-05-14 \| film_background] The user is a filmmaker and passionate film enthusiast who has completed a year-long cinematography cou…
  - [card:9eff5765-221f-4860-8ede-5f69d096e43c] [2025-03-30 \| gardening_interest] The user has recently taken up gardening and planted an herb garden in the backyard with basil, mint…
  - [card:0157a822-ded9-479a-a45e-1cc83ff19b0f] 卡片：0157a822-ded9-479a-a45e-1cc83ff19b0f \| 类别：profile \| 版本：1 \| 对象：user \| 日期：2025-01-22 正文：The user has a strong, sustained passion f…
  - [card:d12f4e47-19e8-4192-90ab-f66bd8ae514b] 卡片：d12f4e47-19e8-4192-90ab-f66bd8ae514b \| 类别：ongoing_fact \| 版本：1 \| 对象：user 正文：[2025-05-16] After networking at a film festival, the …

### `PM-P9-21` (`track_full_preference_evolution` · 首次消失：`llm_context`)
- **Question**: I hosted a community discussion about memorable remakes, exploring what they added to the original narratives. It sparked some fascinating conversations, especially as participants shared their personal experiences with the remakes they lo…
- **Gold**: (c)
- **Model Answer**: <final_answer>(d)</final_answer>
- **Judge / Root Cause**: 证据已入上下文但推理/偏好/时序答错：官方多选精确匹配: pred=(d) vs gold=(c)
- **S3 Rewritten**: `I hosted a community discussion about memorable remakes, exploring what they added to the original narratives. It sparked some fascinating conversations, especially as participant…`
- **Top Recalled**:
  - [card:5a35db3f-32bf-4f2e-8aa0-dfc1b0036527] [2025-05-14 \| film_background] The user is a filmmaker and passionate film enthusiast who has completed a year-long cinematography cou…
  - [card:9eff5765-221f-4860-8ede-5f69d096e43c] [2025-03-30 \| gardening_interest] The user has recently taken up gardening and planted an herb garden in the backyard with basil, mint…
  - [card:ec16fae2-65c6-439e-9a25-d6dc10a22da9] 卡片：ec16fae2-65c6-439e-9a25-d6dc10a22da9 \| 类别：ongoing_fact \| 版本：1 \| 对象：user 正文：[2025-03-27] The user wrote an article comparing a cla…
  - [card:176c2fd4-bcca-417f-be38-5ce22a1aab09] 卡片：176c2fd4-bcca-417f-be38-5ce22a1aab09 \| 类别：ongoing_fact \| 版本：1 \| 对象：user 正文：[2025-02-16] The user attended a local film festival a…
