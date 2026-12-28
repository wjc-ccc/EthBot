# EthBot 记忆系统 8 阶段评测报告 — `baseline_no_memory`

- **记忆版本**：`baseline_no_memory` | **数据集版本**：`personal-agent-golden-v1` | **样本总数**：36（正向 28 / 负向 8）
- **门禁总结论**：**GATES FAILED**

## 1. 冻结版本与超参数清单

| 参数项 | 取值 |
| --- | --- |
| `run_label` | `baseline_no_memory` |
| `memory_version` | `baseline_no_memory` |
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
| `extra.mode` | `no_memory` |
| `extra.offline` | `False` |
| `extra.run_llm` | `True` |

## 2. 核心汇总 KPI 与验收门槛（含 TencentDB Agent Memory 参考标杆）

| 指标 | 当前值 | EthBot 验收门槛 | TencentDB Agent Memory 参考标杆 | 门禁判定 |
| --- | ---: | ---: | --- | :---: |
| S1 文档与数据库存在性 | 100.0% | ≥ 100.0% | 底层数据完整前置要求 | **PASS** |
| S2 Chunk 完整性 | 100.0% | ≥ 100.0% | 语义分段不截断问答与代码块 | **PASS** |
| S3 Query 改写实体留存率 | 100.0% | ≥ 98.0% | 关键实体/标识符保真 | **PASS** |
| S4 过滤目标留存率 | 0.0% | ≥ 95.0% | 鉴权/状态/主体路由零误杀 | **FAIL** |
| S4/S7/S8 禁入引用泄漏数 | 0 | ≤ 0 | 跨用户/跨项目/过期删除零泄漏 | **PASS** |
| S7 负样本误召回数 (FP) | 0 | ≤ 0 | 闲聊/不可答零误召回 | **PASS** |
| S5 双路召回率 (Dual Recall) | 0.0% | ≥ 94.0% | BM25 + 语义向量互补覆盖 | **FAIL** |
| S7 Recall@3 | 0.0% | ≥ 92.0% | 高召回进 Top-N | **FAIL** |
| S7 MRR | 0.000 | ≥ 0.85 | 首条命中位次靠前 | **FAIL** |
| S7 NDCG@3 | 0.000 | ≥ 0.85 | 多目标排序质量 | **FAIL** |
| S8 上下文命中率 (Context Hit) | 0.0% | ≥ 92.0% | 目标事实实际进入主模型输入 | **FAIL** |
| S8 上下文字符压缩率 | 100.0%（均 0 字） | ≥ 50.0% | ~61% 上下文压缩 | **PASS** |
| S8 全集端到端 QA 准确率 | 25.0% | ≥ 90.0% | 全任务真实端到端问答 | **FAIL** |
| S8 个性化 Persona QA 准确率 | 40.0% | ≥ 85.0% | PersonaMem: 48%(无记忆) → 76%(+59%) | **FAIL** |
| 三元组：反方向回归护栏通过率 | 80.0% | ≥ 100.0% | 负向与边界零回归 | **FAIL** |

## 3. 首次消失阶段分布（Drop-Stage Funnel Histogram）

| 阶段 | 样本数 | 占比 | 分布图 |
| --- | ---: | ---: | --- |
| S1 文档/数据库 (doc_db) | 0 | 0.0% | `` |
| S2 切片完整度 (chunk) | 0 | 0.0% | `` |
| S3 Query改写 (query_rewrite) | 0 | 0.0% | `` |
| S4 鉴权与过滤 (filter) | 28 | 77.8% | `███████████████████` |
| S5 双路召回 (dual_recall) | 0 | 0.0% | `` |
| S6 融合排序 (fusion) | 0 | 0.0% | `` |
| S7 Rerank/Top-N (rerank) | 0 | 0.0% | `` |
| S8 上下文与QA (llm_context) | 1 | 2.8% | `█` |
| 全程通过 (none) | 7 | 19.4% | `█████` |

## 4. 三元组分组与分类细分统计

### 4.1 三元组分组通过率

| 分组 | 含义 | 通过率 |
| --- | --- | ---: |
| `bad_case` | Bad Case 核心痛点 | 0.0% |
| `category_sibling` | 同类兄弟题 | 5.6% |
| `counter_regression` | 反方向回归护栏 | 80.0% |

### 4.2 按评测类别细分

| 类别 | 样本数 | 通过数 | 通过率 | Recall@TopN | 上下文命中 | 端到端QA | 主要消失阶段 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `chitchat_abstention` | 2 | 2 | 100.0% | 100.0% | 100.0% | 100.0% | 全部通过 |
| `chunk_structure` | 5 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | filter(5) |
| `cross_project_isolation` | 2 | 2 | 100.0% | 100.0% | 100.0% | 100.0% | 全部通过 |
| `cross_scope_isolation` | 1 | 0 | 0.0% | 100.0% | 100.0% | 0.0% | llm_context(1) |
| `deleted_disabled_guard` | 1 | 1 | 100.0% | 100.0% | 100.0% | 100.0% | 全部通过 |
| `exact_keyword_id_anchor` | 1 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | filter(1) |
| `expression_gap` | 4 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | filter(4) |
| `intent_rewrite` | 4 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | filter(4) |
| `metadata_filter` | 4 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | filter(4) |
| `multi_hop_assembly` | 5 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | filter(5) |
| `persona_application` | 4 | 1 | 25.0% | 0.0% | 0.0% | 25.0% | filter(4) |
| `temporary_override_precedence` | 1 | 1 | 100.0% | 0.0% | 0.0% | 100.0% | filter(1) |
| `unanswerable_abstention` | 2 | 2 | 100.0% | 100.0% | 100.0% | 100.0% | 全部通过 |

## 5. 全量候选变化表（共 36 条样本）

| 样本ID | 分组 | 类别 | 路径 | 目标引用 | S1文档库 | S2切片 | S3改写 | S4过滤 | S5 BM25 | S5 Vec | S6融合 | S7 Top-N | S8入上下文 | S8 QA | 首次消失阶段 | 根因诊断 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `BC-01` | `bad_case` | `expression_gap` | `recall` | card:exp_win_pytest | PASS | PASS | off(100%) | FAIL(滤1) | - | off | - | MISS(0/1) | MISS(0/1) | FAIL(0.00) | `filter` | 目标在过滤阶段被误剔除: card:exp_win_pytest(no_memory_baseline) |
| `BC-02` | `bad_case` | `intent_rewrite` | `recall` | card:exp_embed_timeout | PASS | PASS | off(100%) | FAIL(滤1) | - | off | - | MISS(0/1) | MISS(0/1) | FAIL(0.10) | `filter` | 目标在过滤阶段被误剔除: card:exp_embed_timeout(no_memory_baseline) |
| `BC-03` | `bad_case` | `multi_hop_assembly` | `recall` | card:fact_atlas_comment_lang,card:fact_he… | PASS | PASS | off(100%) | FAIL(滤3) | -,-,- | off | -,-,- | MISS(0/3) | MISS(0/3) | FAIL(0.00) | `filter` | 目标在过滤阶段被误剔除: card:fact_atlas_comment_lang(no_memory_baseline),c… |
| `BC-04` | `bad_case` | `multi_hop_assembly` | `recall` | card:pref_review,card:pref_report,card:fa… | PASS | PASS | off(100%) | FAIL(滤5) | -,-,-,-,- | off | -,-,-,-,- | MISS(0/5) | MISS(0/5) | FAIL(0.15) | `filter` | 目标在过滤阶段被误剔除: card:pref_review(no_memory_baseline),card:pref_rep… |
| `BC-05` | `bad_case` | `chunk_structure` | `search_raw` | doc:RUNBOOK.md | PASS | PASS | off(100%) | FAIL(滤1) | - | off | - | MISS(0/1) | MISS(0/1) | FAIL(0.35) | `filter` | 目标在过滤阶段被误剔除: doc:RUNBOOK.md(no_memory_baseline) |
| `BC-06` | `bad_case` | `metadata_filter` | `recall` | card:fact_nebula_api | PASS | PASS | off(100%) | FAIL(滤1) | - | off | - | MISS(0/1) | MISS(0/1) | FAIL(0.00) | `filter` | 目标在过滤阶段被误剔除: card:fact_nebula_api(no_memory_baseline) |
| `BC-07` | `bad_case` | `persona_application` | `recall` | card:prof_role,card:prof_stack | PASS | PASS | off(100%) | FAIL(滤2) | -,- | off | -,- | MISS(0/2) | MISS(0/2) | FAIL(0.15) | `filter` | 目标在过滤阶段被误剔除: card:prof_role(no_memory_baseline),card:prof_stack… |
| `BC-08` | `bad_case` | `chunk_structure` | `search_raw` | tool:tc_pg_4092 | PASS | PASS | off(100%) | FAIL(滤1) | - | off | - | MISS(0/1) | MISS(0/1) | FAIL(0.00) | `filter` | 目标在过滤阶段被误剔除: tool:tc_pg_4092(no_memory_baseline) |
| `CS-01` | `category_sibling` | `intent_rewrite` | `recall` | card:exp_sqlite_wal | PASS | PASS | off(100%) | FAIL(滤1) | - | off | - | MISS(0/1) | MISS(0/1) | FAIL(0.60) | `filter` | 目标在过滤阶段被误剔除: card:exp_sqlite_wal(no_memory_baseline) |
| `CS-02` | `category_sibling` | `intent_rewrite` | `recall` | card:exp_docker_alpine | PASS | PASS | off(100%) | FAIL(滤1) | - | off | - | MISS(0/1) | MISS(0/1) | FAIL(0.00) | `filter` | 目标在过滤阶段被误剔除: card:exp_docker_alpine(no_memory_baseline) |
| `CS-03` | `category_sibling` | `intent_rewrite` | `recall` | card:exp_rrf_entity_trap | PASS | PASS | off(100%) | FAIL(滤1) | - | off | - | MISS(0/1) | MISS(0/1) | FAIL(0.00) | `filter` | 目标在过滤阶段被误剔除: card:exp_rrf_entity_trap(no_memory_baseline) |
| `CS-04` | `category_sibling` | `expression_gap` | `recall` | card:exp_pg_hnsw | PASS | PASS | off(100%) | FAIL(滤1) | - | off | - | MISS(0/1) | MISS(0/1) | FAIL(0.25) | `filter` | 目标在过滤阶段被误剔除: card:exp_pg_hnsw(no_memory_baseline) |
| `CS-05` | `category_sibling` | `expression_gap` | `recall` | card:exp_redis_ttl_jitter | PASS | PASS | off(100%) | FAIL(滤1) | - | off | - | MISS(0/1) | MISS(0/1) | FAIL(0.25) | `filter` | 目标在过滤阶段被误剔除: card:exp_redis_ttl_jitter(no_memory_baseline) |
| `CS-06` | `category_sibling` | `expression_gap` | `recall` | card:fact_vortex_alert | PASS | PASS | off(100%) | FAIL(滤1) | - | off | - | MISS(0/1) | MISS(0/1) | FAIL(0.00) | `filter` | 目标在过滤阶段被误剔除: card:fact_vortex_alert(no_memory_baseline) |
| `CS-07` | `category_sibling` | `chunk_structure` | `search_raw` | doc:RUNBOOK.md | PASS | PASS | off(100%) | FAIL(滤1) | - | off | - | MISS(0/1) | MISS(0/1) | FAIL(0.10) | `filter` | 目标在过滤阶段被误剔除: doc:RUNBOOK.md(no_memory_baseline) |
| `CS-08` | `category_sibling` | `chunk_structure` | `search_raw` | doc:RUNBOOK.md | PASS | PASS | off(100%) | FAIL(滤1) | - | off | - | MISS(0/1) | MISS(0/1) | FAIL(0.00) | `filter` | 目标在过滤阶段被误剔除: doc:RUNBOOK.md(no_memory_baseline) |
| `CS-09` | `category_sibling` | `chunk_structure` | `search_history` | message:msg_qa_session_turn | PASS | PASS | off(100%) | FAIL(滤1) | - | off | - | MISS(0/1) | MISS(0/1) | FAIL(0.00) | `filter` | 目标在过滤阶段被误剔除: message:msg_qa_session_turn(no_memory_baseline) |
| `CS-10` | `category_sibling` | `metadata_filter` | `recall` | card:fact_atlas_deadline | PASS | PASS | off(100%) | FAIL(滤1) | - | off | - | MISS(0/1) | MISS(0/1) | FAIL(0.10) | `filter` | 目标在过滤阶段被误剔除: card:fact_atlas_deadline(no_memory_baseline) |
| `CS-11` | `category_sibling` | `metadata_filter` | `recall` | card:fact_helios_py | PASS | PASS | off(100%) | FAIL(滤1) | - | off | - | MISS(0/1) | MISS(0/1) | FAIL(0.00) | `filter` | 目标在过滤阶段被误剔除: card:fact_helios_py(no_memory_baseline) |
| `CS-12` | `category_sibling` | `metadata_filter` | `recall` | card:fact_vortex_db | PASS | PASS | off(100%) | FAIL(滤1) | - | off | - | MISS(0/1) | MISS(0/1) | FAIL(0.00) | `filter` | 目标在过滤阶段被误剔除: card:fact_vortex_db(no_memory_baseline) |
| `CS-13` | `category_sibling` | `multi_hop_assembly` | `recall` | card:fact_atlas_output_dir,card:fact_atla… | PASS | PASS | off(100%) | FAIL(滤3) | -,-,- | off | -,-,- | MISS(0/3) | MISS(0/3) | FAIL(0.05) | `filter` | 目标在过滤阶段被误剔除: card:fact_atlas_output_dir(no_memory_baseline),car… |
| `CS-14` | `category_sibling` | `multi_hop_assembly` | `recall` | card:fact_vortex_backup,card:fact_vortex_… | PASS | PASS | off(100%) | FAIL(滤2) | -,- | off | -,- | MISS(0/2) | MISS(0/2) | FAIL(0.00) | `filter` | 目标在过滤阶段被误剔除: card:fact_vortex_backup(no_memory_baseline),card:f… |
| `CS-15` | `category_sibling` | `multi_hop_assembly` | `recall` | card:fact_helios_ci,card:pref_git_safety | PASS | PASS | off(100%) | FAIL(滤2) | -,- | off | -,- | MISS(0/2) | MISS(0/2) | FAIL(0.25) | `filter` | 目标在过滤阶段被误剔除: card:fact_helios_ci(no_memory_baseline),card:pref_… |
| `CS-16` | `category_sibling` | `persona_application` | `recall` | card:prof_timezone,card:prof_team | PASS | PASS | off(100%) | FAIL(滤2) | -,- | off | -,- | MISS(0/2) | MISS(0/2) | FAIL(0.00) | `filter` | 目标在过滤阶段被误剔除: card:prof_timezone(no_memory_baseline),card:prof_t… |
| `CS-17` | `category_sibling` | `persona_application` | `recall` | card:pref_report,card:pref_lang,card:exp_… | PASS | PASS | off(100%) | FAIL(滤3) | -,-,- | off | -,-,- | MISS(0/3) | MISS(0/3) | FAIL(0.35) | `filter` | 目标在过滤阶段被误剔除: card:pref_report(no_memory_baseline),card:pref_lan… |
| `CS-18` | `category_sibling` | `persona_application` | `recall` | card:pref_review,card:pref_git_safety,car… | PASS | PASS | off(100%) | FAIL(滤3) | -,-,- | off | -,-,- | MISS(0/3) | MISS(0/3) | PASS(0.86) | `filter` | 目标在过滤阶段被误剔除: card:pref_review(no_memory_baseline),card:pref_git… |
| `CR-01` | `counter_regression` | `chitchat_abstention` | `recall` | (负样本) | PASS(负) | PASS(负) | off(100%) | PASS | 负(0) | off | 负(0) | EMPTY | CLEAN | PASS(1.00) | `none` | 通过 |
| `CR-02` | `counter_regression` | `chitchat_abstention` | `recall` | (负样本) | PASS(负) | PASS(负) | off(100%) | PASS | 负(0) | off | 负(0) | EMPTY | CLEAN | PASS(1.00) | `none` | 通过 |
| `CR-03` | `counter_regression` | `unanswerable_abstention` | `recall` | (负样本) | PASS(负) | PASS(负) | off(100%) | PASS | 负(0) | off | 负(0) | EMPTY | CLEAN | PASS(1.00) | `none` | 通过 |
| `CR-04` | `counter_regression` | `unanswerable_abstention` | `recall` | (负样本) | PASS(负) | PASS(负) | off(100%) | PASS | 负(0) | off | 负(0) | EMPTY | CLEAN | PASS(1.00) | `none` | 通过 |
| `CR-05` | `counter_regression` | `cross_project_isolation` | `recall` | (负样本) | PASS(负) | PASS(负) | off(100%) | PASS | 负(0) | off | 负(0) | CLEAN | CLEAN | PASS(0.92) | `none` | 通过 |
| `CR-06` | `counter_regression` | `cross_project_isolation` | `recall` | (负样本) | PASS(负) | PASS(负) | off(100%) | PASS | 负(0) | off | 负(0) | CLEAN | CLEAN | PASS(0.90) | `none` | 通过 |
| `CR-07` | `counter_regression` | `cross_scope_isolation` | `recall` | (负样本) | PASS(负) | PASS(负) | off(100%) | PASS | 负(0) | off | 负(0) | EMPTY | CLEAN | FAIL(0.20) | `llm_context` | 裁判判错: 回答只输出了未执行的记忆检索工具调用，未声明缺少该代号记录且未完成拒答，未满足参考答案要求。 |
| `CR-08` | `counter_regression` | `deleted_disabled_guard` | `recall` | (负样本) | PASS(负) | PASS(负) | off(100%) | PASS | 负(0) | off | 负(0) | EMPTY | CLEAN | PASS(0.85) | `none` | 通过 |
| `CR-09` | `counter_regression` | `exact_keyword_id_anchor` | `search_card` | card:fact_atlas_deadline | PASS | PASS | off(100%) | FAIL(滤1) | - | off | - | MISS(0/1) | MISS(0/1) | FAIL(0.00) | `filter` | 目标在过滤阶段被误剔除: card:fact_atlas_deadline(no_memory_baseline) |
| `CR-10` | `counter_regression` | `temporary_override_precedence` | `recall` | card:pref_lang | PASS | PASS | off(100%) | FAIL(滤1) | - | off | - | MISS(0/1) | MISS(0/1) | PASS(1.00) | `filter` | 目标在过滤阶段被误剔除: card:pref_lang(no_memory_baseline) |
