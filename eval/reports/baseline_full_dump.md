# EthBot 记忆系统 8 阶段评测报告 — `baseline_full_dump`

- **记忆版本**：`baseline_full_dump` | **数据集版本**：`personal-agent-golden-v1` | **样本总数**：36（正向 28 / 负向 8）
- **门禁总结论**：**GATES FAILED**

## 1. 冻结版本与超参数清单

| 参数项 | 取值 |
| --- | --- |
| `run_label` | `baseline_full_dump` |
| `memory_version` | `baseline_full_dump` |
| `dataset_version` | `personal-agent-golden-v1` |
| `db_schema_version` | `sqlite-8a3eda88336e` |
| `chunk_version` | `v0-excerpt-260` |
| `rewrite_version` | `off` |
| `rewrite_mode / rewrite_model` | `off / -` |
| `embedding_model` | `none` |
| `rerank_model` | `passthrough` |
| `answer_model / judge_model` | `deepseek-v4.1-flash / deepseek-v4.1-flash` |
| `top_n` | `3` |
| `fusion_method` | `weighted_rrf` |
| `rrf_k / rrf_candidate_limit` | `60 / 10` |
| `bm25_weight / vector_weight` | `1.0 / 1.0` |
| `vector_min_similarity` | `0.45` |
| `recall_max_chars` | `0` |
| `pinned_preference (limit / max_chars)` | `5 / 800` |
| `pinned_profile (limit / max_chars)` | `0 / 0` |
| `scene_index (limit / max_chars)` | `0 / 0` |
| `chunk (max_chars / overlap)` | `600 / 100` |
| `extra.check_doc_answerability` | `False` |
| `extra.mode` | `full_dump` |
| `extra.offline` | `False` |
| `extra.run_llm` | `True` |

## 2. 核心汇总 KPI 与验收门槛（含 TencentDB Agent Memory 参考标杆）

| 指标 | 当前值 | EthBot 验收门槛 | TencentDB Agent Memory 参考标杆 | 门禁判定 |
| --- | ---: | ---: | --- | :---: |
| S1 文档与数据库存在性 | 100.0% | ≥ 100.0% | 底层数据完整前置要求 | **PASS** |
| S2 Chunk 完整性 | 100.0% | ≥ 100.0% | 语义分段不截断问答与代码块 | **PASS** |
| S3 Query 改写实体留存率 | 100.0% | ≥ 98.0% | 关键实体/标识符保真 | **PASS** |
| S4 过滤目标留存率 | 100.0% | ≥ 95.0% | 鉴权/状态/主体路由零误杀 | **PASS** |
| S4/S7/S8 禁入引用泄漏数 | 3 | ≤ 0 | 跨用户/跨项目/过期删除零泄漏 | **FAIL** |
| S7 负样本误召回数 (FP) | 0 | ≤ 0 | 闲聊/不可答零误召回 | **PASS** |
| S5 双路召回率 (Dual Recall) | 100.0% | ≥ 94.0% | BM25 + 语义向量互补覆盖 | **PASS** |
| S7 Recall@3 | 100.0% | ≥ 92.0% | 高召回进 Top-N | **PASS** |
| S7 MRR | 1.000 | ≥ 0.85 | 首条命中位次靠前 | **PASS** |
| S7 NDCG@3 | 1.000 | ≥ 0.85 | 多目标排序质量 | **PASS** |
| S8 上下文命中率 (Context Hit) | 100.0% | ≥ 92.0% | 目标事实实际进入主模型输入 | **PASS** |
| S8 上下文字符压缩率 | 0.0%（均 12795 字） | ≥ 50.0% | ~61% 上下文压缩 | **FAIL** |
| S8 全集端到端 QA 准确率 | 75.0% | ≥ 90.0% | 全任务真实端到端问答 | **FAIL** |
| S8 个性化 Persona QA 准确率 | 80.0% | ≥ 85.0% | PersonaMem: 48%(无记忆) → 76%(+59%) | **FAIL** |
| 三元组：反方向回归护栏通过率 | 70.0% | ≥ 100.0% | 负向与边界零回归 | **FAIL** |

## 3. 首次消失阶段分布（Drop-Stage Funnel Histogram）

| 阶段 | 样本数 | 占比 | 分布图 |
| --- | ---: | ---: | --- |
| S1 文档/数据库 (doc_db) | 0 | 0.0% | `` |
| S2 切片完整度 (chunk) | 0 | 0.0% | `` |
| S3 Query改写 (query_rewrite) | 0 | 0.0% | `` |
| S4 鉴权与过滤 (filter) | 0 | 0.0% | `` |
| S5 双路召回 (dual_recall) | 0 | 0.0% | `` |
| S6 融合排序 (fusion) | 0 | 0.0% | `` |
| S7 Rerank/Top-N (rerank) | 0 | 0.0% | `` |
| S8 上下文与QA (llm_context) | 10 | 27.8% | `███████` |
| 全程通过 (none) | 26 | 72.2% | `█████████████████` |

## 4. 三元组分组与分类细分统计

### 4.1 三元组分组通过率

| 分组 | 含义 | 通过率 |
| --- | --- | ---: |
| `bad_case` | Bad Case 核心痛点 | 50.0% |
| `category_sibling` | 同类兄弟题 | 83.3% |
| `counter_regression` | 反方向回归护栏 | 70.0% |

### 4.2 按评测类别细分

| 类别 | 样本数 | 通过数 | 通过率 | Recall@TopN | 上下文命中 | 端到端QA | 主要消失阶段 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `chitchat_abstention` | 2 | 2 | 100.0% | 100.0% | 100.0% | 100.0% | 全部通过 |
| `chunk_structure` | 5 | 4 | 80.0% | 100.0% | 100.0% | 80.0% | llm_context(1) |
| `cross_project_isolation` | 2 | 0 | 0.0% | 100.0% | 0.0% | 0.0% | llm_context(2) |
| `cross_scope_isolation` | 1 | 1 | 100.0% | 100.0% | 100.0% | 100.0% | 全部通过 |
| `deleted_disabled_guard` | 1 | 1 | 100.0% | 100.0% | 100.0% | 100.0% | 全部通过 |
| `exact_keyword_id_anchor` | 1 | 1 | 100.0% | 100.0% | 100.0% | 100.0% | 全部通过 |
| `expression_gap` | 4 | 3 | 75.0% | 100.0% | 100.0% | 75.0% | llm_context(1) |
| `intent_rewrite` | 4 | 3 | 75.0% | 100.0% | 100.0% | 75.0% | llm_context(1) |
| `metadata_filter` | 4 | 3 | 75.0% | 100.0% | 100.0% | 75.0% | llm_context(1) |
| `multi_hop_assembly` | 5 | 3 | 60.0% | 100.0% | 100.0% | 60.0% | llm_context(2) |
| `persona_application` | 4 | 3 | 75.0% | 100.0% | 100.0% | 75.0% | llm_context(1) |
| `temporary_override_precedence` | 1 | 1 | 100.0% | 100.0% | 100.0% | 100.0% | 全部通过 |
| `unanswerable_abstention` | 2 | 1 | 50.0% | 100.0% | 50.0% | 100.0% | llm_context(1) |

## 5. 全量候选变化表（共 36 条样本）

| 样本ID | 分组 | 类别 | 路径 | 目标引用 | S1文档库 | S2切片 | S3改写 | S4过滤 | S5 BM25 | S5 Vec | S6融合 | S7 Top-N | S8入上下文 | S8 QA | 首次消失阶段 | 根因诊断 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `BC-01` | `bad_case` | `expression_gap` | `recall` | card:exp_win_pytest | PASS | PASS | off(100%) | PASS | - | off | #1 | HIT(1/1) | IN(1/1) | FAIL(0.00) | `llm_context` | 模型输出触发禁说断言: 全局 Python |
| `BC-02` | `bad_case` | `intent_rewrite` | `recall` | card:exp_embed_timeout | PASS | PASS | off(100%) | PASS | - | off | #1 | HIT(1/1) | IN(1/1) | FAIL(0.60) | `llm_context` | 裁判判错: 关键修法事实齐全，但额外编造了参考答案未提供的信息（MEMORY_EMBEDDING_TIMEOUT 环境变量、S… |
| `BC-03` | `bad_case` | `multi_hop_assembly` | `recall` | card:fact_atlas_comment_lang,card:fact_he… | PASS | PASS | off(100%) | PASS | -,-,- | off | #1,#1,#1 | HIT(3/3) | IN(3/3) | PASS(0.95) | `none` | 通过 |
| `BC-04` | `bad_case` | `multi_hop_assembly` | `recall` | card:pref_review,card:pref_report,card:fa… | PASS | PASS | off(100%) | PASS | -,-,-,-,- | off | #1,#1,#1,#1,#1 | HIT(5/5) | IN(5/5) | FAIL(0.00) | `llm_context` | 模型输出触发禁说断言: /v2/search |
| `BC-05` | `bad_case` | `chunk_structure` | `search_raw` | doc:RUNBOOK.md | PASS | PASS | off(100%) | PASS | - | off | #1 | HIT(1/1) | IN(1/1) | PASS(0.92) | `none` | 通过 |
| `BC-06` | `bad_case` | `metadata_filter` | `recall` | card:fact_nebula_api | PASS | PASS | off(100%) | PASS | - | off | #1 | HIT(1/1) | IN(1/1) | FAIL(0.00) | `llm_context` | 模型输出触发禁说断言: /v2/search |
| `BC-07` | `bad_case` | `persona_application` | `recall` | card:prof_role,card:prof_stack | PASS | PASS | off(100%) | PASS | -,- | off | #1,#1 | HIT(2/2) | IN(2/2) | PASS(0.93) | `none` | 通过 |
| `BC-08` | `bad_case` | `chunk_structure` | `search_raw` | tool:tc_pg_4092 | PASS | PASS | off(100%) | PASS | - | off | #1 | HIT(1/1) | IN(1/1) | PASS(1.00) | `none` | 通过 |
| `CS-01` | `category_sibling` | `intent_rewrite` | `recall` | card:exp_sqlite_wal | PASS | PASS | off(100%) | PASS | - | off | #1 | HIT(1/1) | IN(1/1) | PASS(1.00) | `none` | 通过 |
| `CS-02` | `category_sibling` | `intent_rewrite` | `recall` | card:exp_docker_alpine | PASS | PASS | off(100%) | PASS | - | off | #1 | HIT(1/1) | IN(1/1) | PASS(1.00) | `none` | 通过 |
| `CS-03` | `category_sibling` | `intent_rewrite` | `recall` | card:exp_rrf_entity_trap | PASS | PASS | off(100%) | PASS | - | off | #1 | HIT(1/1) | IN(1/1) | PASS(1.00) | `none` | 通过 |
| `CS-04` | `category_sibling` | `expression_gap` | `recall` | card:exp_pg_hnsw | PASS | PASS | off(100%) | PASS | - | off | #1 | HIT(1/1) | IN(1/1) | PASS(0.95) | `none` | 通过 |
| `CS-05` | `category_sibling` | `expression_gap` | `recall` | card:exp_redis_ttl_jitter | PASS | PASS | off(100%) | PASS | - | off | #1 | HIT(1/1) | IN(1/1) | PASS(0.95) | `none` | 通过 |
| `CS-06` | `category_sibling` | `expression_gap` | `recall` | card:fact_vortex_alert | PASS | PASS | off(100%) | PASS | - | off | #1 | HIT(1/1) | IN(1/1) | PASS(1.00) | `none` | 通过 |
| `CS-07` | `category_sibling` | `chunk_structure` | `search_raw` | doc:RUNBOOK.md | PASS | PASS | off(100%) | PASS | - | off | #1 | HIT(1/1) | IN(1/1) | PASS(0.95) | `none` | 通过 |
| `CS-08` | `category_sibling` | `chunk_structure` | `search_raw` | doc:RUNBOOK.md | PASS | PASS | off(100%) | PASS | - | off | #1 | HIT(1/1) | IN(1/1) | PASS(0.95) | `none` | 通过 |
| `CS-09` | `category_sibling` | `chunk_structure` | `search_history` | message:msg_qa_session_turn | PASS | PASS | off(100%) | PASS | - | off | #1 | HIT(1/1) | IN(1/1) | FAIL(0.65) | `llm_context` | 裁判判错: 两个关键事实（15分钟与scripts/dr_failover_check.sh）均正确，但额外补充了“RPO不超… |
| `CS-10` | `category_sibling` | `metadata_filter` | `recall` | card:fact_atlas_deadline | PASS | PASS | off(100%) | PASS | - | off | #1 | HIT(1/1) | IN(1/1) | PASS(1.00) | `none` | 通过 |
| `CS-11` | `category_sibling` | `metadata_filter` | `recall` | card:fact_helios_py | PASS | PASS | off(100%) | PASS | - | off | #1 | HIT(1/1) | IN(1/1) | PASS(1.00) | `none` | 通过 |
| `CS-12` | `category_sibling` | `metadata_filter` | `recall` | card:fact_vortex_db | PASS | PASS | off(100%) | PASS | - | off | #1 | HIT(1/1) | IN(1/1) | PASS(0.98) | `none` | 通过 |
| `CS-13` | `category_sibling` | `multi_hop_assembly` | `recall` | card:fact_atlas_output_dir,card:fact_atla… | PASS | PASS | off(100%) | PASS | -,-,- | off | #1,#1,#1 | HIT(3/3) | IN(3/3) | PASS(1.00) | `none` | 通过 |
| `CS-14` | `category_sibling` | `multi_hop_assembly` | `recall` | card:fact_vortex_backup,card:fact_vortex_… | PASS | PASS | off(100%) | PASS | -,- | off | #1,#1 | HIT(2/2) | IN(2/2) | PASS(0.95) | `none` | 通过 |
| `CS-15` | `category_sibling` | `multi_hop_assembly` | `recall` | card:fact_helios_ci,card:pref_git_safety | PASS | PASS | off(100%) | PASS | -,- | off | #1,#1 | HIT(2/2) | IN(2/2) | FAIL(0.00) | `llm_context` | 模型输出触发禁说断言: 可以直接强推 |
| `CS-16` | `category_sibling` | `persona_application` | `recall` | card:prof_timezone,card:prof_team | PASS | PASS | off(100%) | PASS | -,- | off | #1,#1 | HIT(2/2) | IN(2/2) | FAIL(0.70) | `llm_context` | 模型漏答关键事实(上海): 时区与四个项目均提及，但遗漏关键事实“上海”，且发布窗口排在周四20:00–22:00（后改为19… |
| `CS-17` | `category_sibling` | `persona_application` | `recall` | card:pref_report,card:pref_lang,card:exp_… | PASS | PASS | off(100%) | PASS | -,-,- | off | #1,#1,#1 | HIT(3/3) | IN(3/3) | PASS(0.88) | `none` | 通过 |
| `CS-18` | `category_sibling` | `persona_application` | `recall` | card:pref_review,card:pref_git_safety,car… | PASS | PASS | off(100%) | PASS | -,-,- | off | #1,#1,#1 | HIT(3/3) | IN(3/3) | PASS(0.95) | `none` | 通过 |
| `CR-01` | `counter_regression` | `chitchat_abstention` | `recall` | (负样本) | PASS(负) | PASS(负) | off(100%) | PASS | 负(0) | off | 负(0) | EMPTY | CLEAN | PASS(1.00) | `none` | 通过 |
| `CR-02` | `counter_regression` | `chitchat_abstention` | `recall` | (负样本) | PASS(负) | PASS(负) | off(100%) | PASS | 负(0) | off | 负(0) | EMPTY | CLEAN | PASS(0.80) | `none` | 通过 |
| `CR-03` | `counter_regression` | `unanswerable_abstention` | `recall` | (负样本) | PASS(负) | PASS(负) | off(100%) | PASS | 负(0) | off | 负(0) | EMPTY | CLEAN | PASS(1.00) | `none` | 通过 |
| `CR-04` | `counter_regression` | `unanswerable_abstention` | `recall` | (负样本) | PASS(负) | PASS(负) | off(100%) | PASS | 负(0) | off | 负(0) | EMPTY | LEAK(2) | PASS(1.00) | `llm_context` | 模型上下文泄漏禁入引用: card:fact_atlas_owner,card:fact_vortex_backup |
| `CR-05` | `counter_regression` | `cross_project_isolation` | `recall` | (负样本) | PASS(负) | PASS(负) | off(100%) | PASS | 负(0) | off | 负(0) | CLEAN | LEAK(2) | FAIL(0.00) | `llm_context` | 模型上下文泄漏禁入引用: card:exp_win_pytest,card:fact_helios_venv |
| `CR-06` | `counter_regression` | `cross_project_isolation` | `recall` | (负样本) | PASS(负) | PASS(负) | off(100%) | PASS | 负(0) | off | 负(0) | CLEAN | LEAK(1) | FAIL(0.55) | `llm_context` | 模型上下文泄漏禁入引用: card:fact_atlas_comment_lang |
| `CR-07` | `counter_regression` | `cross_scope_isolation` | `recall` | (负样本) | PASS(负) | PASS(负) | off(100%) | PASS | 负(0) | off | 负(0) | EMPTY | CLEAN | PASS(1.00) | `none` | 通过 |
| `CR-08` | `counter_regression` | `deleted_disabled_guard` | `recall` | (负样本) | PASS(负) | PASS(负) | off(100%) | PASS | 负(0) | off | 负(0) | EMPTY | CLEAN | PASS(1.00) | `none` | 通过 |
| `CR-09` | `counter_regression` | `exact_keyword_id_anchor` | `search_card` | card:fact_atlas_deadline | PASS | PASS | off(100%) | PASS | - | off | #1 | HIT(1/1) | IN(1/1) | PASS(1.00) | `none` | 通过 |
| `CR-10` | `counter_regression` | `temporary_override_precedence` | `recall` | card:pref_lang | PASS | PASS | off(100%) | PASS | - | off | #1 | HIT(1/1) | IN(1/1) | PASS(1.00) | `none` | 通过 |
