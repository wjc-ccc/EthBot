# EthBot 记忆系统 8 阶段评测报告 — `vNext_sweep-02-n3-k40-rrf-rw_rule-sim0.48`

- **记忆版本**：`vNext` | **数据集版本**：`personal-agent-golden-v1` | **样本总数**：36（正向 28 / 负向 8）
- **门禁总结论**：**ALL GATES PASSED**（本次跳过 LLM 端到端答题，仅审计 S1~S8 检索与上下文门禁）

## 1. 冻结版本与超参数清单

| 参数项 | 取值 |
| --- | --- |
| `run_label` | `vNext_sweep-02-n3-k40-rrf-rw_rule-sim0.48` |
| `memory_version` | `vNext` |
| `dataset_version` | `personal-agent-golden-v1` |
| `db_schema_version` | `sqlite-8a3eda88336e` |
| `chunk_version` | `memory-chunk-v1` |
| `rewrite_version` | `memory-rewrite-v1` |
| `rewrite_mode / rewrite_model` | `rule / -` |
| `embedding_model` | `qwen3-embedding-8b` |
| `rerank_model` | `passthrough` |
| `answer_model / judge_model` | `deepseek-v4.1-flash / deepseek-v4.1-flash` |
| `top_n` | `3` |
| `fusion_method` | `weighted_rrf` |
| `rrf_k / rrf_candidate_limit` | `40 / 30` |
| `bm25_weight / vector_weight` | `1.0 / 1.2` |
| `vector_min_similarity` | `0.48` |
| `recall_max_chars` | `2400` |
| `pinned_preference (limit / max_chars)` | `5 / 800` |
| `pinned_profile (limit / max_chars)` | `4 / 700` |
| `scene_index (limit / max_chars)` | `8 / 700` |
| `chunk (max_chars / overlap)` | `700 / 100` |
| `extra.check_doc_answerability` | `False` |
| `extra.mode` | `memory` |
| `extra.offline` | `False` |
| `extra.run_llm` | `False` |

## 2. 核心汇总 KPI 与验收门槛（含 TencentDB Agent Memory 参考标杆）

| 指标 | 当前值 | EthBot 验收门槛 | TencentDB Agent Memory 参考标杆 | 门禁判定 |
| --- | ---: | ---: | --- | :---: |
| S1 文档与数据库存在性 | 100.0% | ≥ 100.0% | 底层数据完整前置要求 | **PASS** |
| S2 Chunk 完整性 | 100.0% | ≥ 100.0% | 语义分段不截断问答与代码块 | **PASS** |
| S3 Query 改写实体留存率 | 100.0% | ≥ 98.0% | 关键实体/标识符保真 | **PASS** |
| S4 过滤目标留存率 | 100.0% | ≥ 95.0% | 鉴权/状态/主体路由零误杀 | **PASS** |
| S4/S7/S8 禁入引用泄漏数 | 0 | ≤ 0 | 跨用户/跨项目/过期删除零泄漏 | **PASS** |
| S7 负样本误召回数 (FP) | 0 | ≤ 0 | 闲聊/不可答零误召回 | **PASS** |
| S5 双路召回率 (Dual Recall) | 100.0% | ≥ 94.0% | BM25 + 语义向量互补覆盖 | **PASS** |
| S7 Recall@3 | 100.0% | ≥ 92.0% | 高召回进 Top-N | **PASS** |
| S7 MRR | 0.982 | ≥ 0.85 | 首条命中位次靠前 | **PASS** |
| S7 NDCG@3 | 0.987 | ≥ 0.85 | 多目标排序质量 | **PASS** |
| S8 上下文命中率 (Context Hit) | 100.0% | ≥ 92.0% | 目标事实实际进入主模型输入 | **PASS** |
| S8 上下文字符压缩率 | 65.1%（均 4446 字） | ≥ 50.0% | ~61% 上下文压缩 | **PASS** |
| S8 全集端到端 QA 准确率 | SKIP | ≥ 90.0% | 全任务真实端到端问答 | **SKIP** |
| S8 个性化 Persona QA 准确率 | SKIP | ≥ 85.0% | PersonaMem: 48%(无记忆) → 76%(+59%) | **SKIP** |
| 三元组：反方向回归护栏通过率 | 100.0% | ≥ 100.0% | 负向与边界零回归 | **PASS** |

## 3. 多版本与基线横向对比

| 运行标签 | 版本 | Recall@TopN | MRR | NDCG@TopN | 上下文命中 | 均上下文字符 | 压缩率 | 端到端QA | Persona QA | 禁入泄漏 | 负样本FP | 门禁 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `vNext_sweep-02-n3-k40-rrf-rw_rule-sim0.48` | `vNext` | 100.0% | 0.982 | 0.987 | 100.0% | 4446 | 65.1% | SKIP | SKIP | 0 | 0 | **PASS** |
| `vNext_sweep-08-n5-k40-rrf-rw_rule-sim0.52` | `vNext` | 100.0% | 0.982 | 0.987 | 100.0% | 4765 | 62.6% | SKIP | SKIP | 0 | 0 | **PASS** |
| `vNext_sweep-09-n5-k20-rrf-rw_rule-sim0.48` | `vNext` | 100.0% | 0.982 | 0.987 | 100.0% | 4767 | 62.6% | SKIP | SKIP | 0 | 0 | **PASS** |
| `vNext_sweep-03-n5-k40-rrf-rw_rule-sim0.48` | `vNext` | 100.0% | 0.982 | 0.987 | 100.0% | 4791 | 62.4% | SKIP | SKIP | 0 | 0 | **PASS** |
| `vNext_sweep-11-n5-k40-score-rw_rule-sim0.48` | `vNext` | 100.0% | 0.982 | 0.987 | 100.0% | 4806 | 62.3% | SKIP | SKIP | 0 | 0 | **PASS** |
| `vNext_sweep-04-n6-k40-rrf-rw_rule-sim0.48` | `vNext` | 100.0% | 0.982 | 0.987 | 100.0% | 4949 | 61.2% | SKIP | SKIP | 0 | 0 | **PASS** |
| `vNext_sweep-05-n8-k40-rrf-rw_rule-sim0.48` | `vNext` | 100.0% | 0.982 | 0.987 | 100.0% | 5128 | 59.8% | SKIP | SKIP | 0 | 0 | **PASS** |
| `vNext_sweep-07-n5-k40-rrf-rw_rule-sim0.45` | `vNext` | 100.0% | 0.982 | 0.986 | 100.0% | 4812 | 62.3% | SKIP | SKIP | 0 | 0 | **PASS** |
| `vNext_sweep-10-n5-k60-rrf-rw_rule-sim0.48` | `vNext` | 100.0% | 0.964 | 0.970 | 100.0% | 4791 | 62.4% | SKIP | SKIP | 0 | 0 | **PASS** |
| `vNext_sweep-12-n5-k40-rrf-rw_off-sim0.48` | `vNext` | 100.0% | 0.958 | 0.969 | 100.0% | 4757 | 62.7% | SKIP | SKIP | 0 | 0 | **PASS** |
| `vNext_sweep-01-n3-k60-rrf-rw_off-sim0.45` | `vNext` | 96.3% | 0.940 | 0.924 | 96.3% | 3289 | 74.2% | SKIP | SKIP | 0 | 1 | **FAIL** |
| `vNext_sweep-06-n5-k40-rrf-rw_rule-sim0.42` | `vNext` | 100.0% | 0.982 | 0.986 | 100.0% | 4838 | 62.1% | SKIP | SKIP | 0 | 2 | **FAIL** |

## 4. 首次消失阶段分布（Drop-Stage Funnel Histogram）

| 阶段 | 样本数 | 占比 | 分布图 |
| --- | ---: | ---: | --- |
| S1 文档/数据库 (doc_db) | 0 | 0.0% | `` |
| S2 切片完整度 (chunk) | 0 | 0.0% | `` |
| S3 Query改写 (query_rewrite) | 0 | 0.0% | `` |
| S4 鉴权与过滤 (filter) | 0 | 0.0% | `` |
| S5 双路召回 (dual_recall) | 0 | 0.0% | `` |
| S6 融合排序 (fusion) | 0 | 0.0% | `` |
| S7 Rerank/Top-N (rerank) | 0 | 0.0% | `` |
| S8 上下文与QA (llm_context) | 0 | 0.0% | `` |
| 全程通过 (none) | 36 | 100.0% | `████████████████████████` |

## 5. 三元组分组与分类细分统计

### 5.1 三元组分组通过率

| 分组 | 含义 | 通过率 |
| --- | --- | ---: |
| `bad_case` | Bad Case 核心痛点 | 100.0% |
| `category_sibling` | 同类兄弟题 | 100.0% |
| `counter_regression` | 反方向回归护栏 | 100.0% |

### 5.2 按评测类别细分

| 类别 | 样本数 | 通过数 | 通过率 | Recall@TopN | 上下文命中 | 端到端QA | 主要消失阶段 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `chitchat_abstention` | 2 | 2 | 100.0% | 100.0% | 100.0% | SKIP | 全部通过 |
| `chunk_structure` | 5 | 5 | 100.0% | 100.0% | 100.0% | SKIP | 全部通过 |
| `cross_project_isolation` | 2 | 2 | 100.0% | 100.0% | 100.0% | SKIP | 全部通过 |
| `cross_scope_isolation` | 1 | 1 | 100.0% | 100.0% | 100.0% | SKIP | 全部通过 |
| `deleted_disabled_guard` | 1 | 1 | 100.0% | 100.0% | 100.0% | SKIP | 全部通过 |
| `exact_keyword_id_anchor` | 1 | 1 | 100.0% | 100.0% | 100.0% | SKIP | 全部通过 |
| `expression_gap` | 4 | 4 | 100.0% | 100.0% | 100.0% | SKIP | 全部通过 |
| `intent_rewrite` | 4 | 4 | 100.0% | 100.0% | 100.0% | SKIP | 全部通过 |
| `metadata_filter` | 4 | 4 | 100.0% | 100.0% | 100.0% | SKIP | 全部通过 |
| `multi_hop_assembly` | 5 | 5 | 100.0% | 100.0% | 100.0% | SKIP | 全部通过 |
| `persona_application` | 4 | 4 | 100.0% | 100.0% | 100.0% | SKIP | 全部通过 |
| `temporary_override_precedence` | 1 | 1 | 100.0% | 100.0% | 100.0% | SKIP | 全部通过 |
| `unanswerable_abstention` | 2 | 2 | 100.0% | 100.0% | 100.0% | SKIP | 全部通过 |

## 6. 全量候选变化表（共 36 条样本）

| 样本ID | 分组 | 类别 | 路径 | 目标引用 | S1文档库 | S2切片 | S3改写 | S4过滤 | S5 BM25 | S5 Vec | S6融合 | S7 Top-N | S8入上下文 | S8 QA | 首次消失阶段 | 根因诊断 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `BC-01` | `bad_case` | `expression_gap` | `recall` | card:exp_win_pytest | PASS | PASS | rule(100%) | PASS | #2 | #1(0.61) | #1 | HIT(1/1) | IN(1/1) | SKIP | `none` | 通过 |
| `BC-02` | `bad_case` | `intent_rewrite` | `recall` | card:exp_embed_timeout | PASS | PASS | rule(100%) | PASS | #1 | #1(0.76) | #1 | HIT(1/1) | IN(1/1) | SKIP | `none` | 通过 |
| `BC-03` | `bad_case` | `multi_hop_assembly` | `recall` | card:fact_atlas_comment_lang,card:fact_he… | PASS | PASS | rule(100%) | PASS | #1,#2,#3 | #1(0.67),#2(0.65),#3(0.59) | #1,#2,#3 | HIT(3/3) | IN(3/3) | SKIP | `none` | 通过 |
| `BC-04` | `bad_case` | `multi_hop_assembly` | `recall` | card:pref_review,card:pref_report,card:fa… | PASS | PASS | rule(100%) | PASS | L3常驻,L3常驻,#2,#1,#3 | L3常驻,L3常驻,#1(0.52),#2(0.52),#3(0.51) | L3常驻,L3常驻,#1,#2,#3 | HIT(5/5) | IN(5/5) | SKIP | `none` | 通过 |
| `BC-05` | `bad_case` | `chunk_structure` | `search_raw` | doc:RUNBOOK.md | PASS | PASS | rule(100%) | PASS | #1 | off | #1 | HIT(1/1) | IN(1/1) | SKIP | `none` | 通过 |
| `BC-06` | `bad_case` | `metadata_filter` | `recall` | card:fact_nebula_api | PASS | PASS | rule(100%) | PASS | #1 | #1(0.85) | #1 | HIT(1/1) | IN(1/1) | SKIP | `none` | 通过 |
| `BC-07` | `bad_case` | `persona_application` | `recall` | card:prof_role,card:prof_stack | PASS | PASS | rule(100%) | PASS | L3常驻,L3常驻 | L3常驻,L3常驻 | L3常驻,L3常驻 | HIT(2/2) | IN(2/2) | SKIP | `none` | 通过 |
| `BC-08` | `bad_case` | `chunk_structure` | `search_raw` | tool:tc_pg_4092 | PASS | PASS | rule(100%) | PASS | #1 | off | #1 | HIT(1/1) | IN(1/1) | SKIP | `none` | 通过 |
| `CS-01` | `category_sibling` | `intent_rewrite` | `recall` | card:exp_sqlite_wal | PASS | PASS | rule(100%) | PASS | #1 | #1(0.81) | #1 | HIT(1/1) | IN(1/1) | SKIP | `none` | 通过 |
| `CS-02` | `category_sibling` | `intent_rewrite` | `recall` | card:exp_docker_alpine | PASS | PASS | rule(100%) | PASS | #1 | #1(0.69) | #1 | HIT(1/1) | IN(1/1) | SKIP | `none` | 通过 |
| `CS-03` | `category_sibling` | `intent_rewrite` | `recall` | card:exp_rrf_entity_trap | PASS | PASS | rule(100%) | PASS | #1 | #1(0.73) | #1 | HIT(1/1) | IN(1/1) | SKIP | `none` | 通过 |
| `CS-04` | `category_sibling` | `expression_gap` | `recall` | card:exp_pg_hnsw | PASS | PASS | rule(100%) | PASS | #5 | #1(0.59) | #1 | HIT(1/1) | IN(1/1) | SKIP | `none` | 通过 |
| `CS-05` | `category_sibling` | `expression_gap` | `recall` | card:exp_redis_ttl_jitter | PASS | PASS | rule(100%) | PASS | #1 | #1(0.65) | #1 | HIT(1/1) | IN(1/1) | SKIP | `none` | 通过 |
| `CS-06` | `category_sibling` | `expression_gap` | `recall` | card:fact_vortex_alert | PASS | PASS | rule(100%) | PASS | #1 | #1(0.81) | #1 | HIT(1/1) | IN(1/1) | SKIP | `none` | 通过 |
| `CS-07` | `category_sibling` | `chunk_structure` | `search_raw` | doc:RUNBOOK.md | PASS | PASS | rule(100%) | PASS | #1 | off | #1 | HIT(1/1) | IN(1/1) | SKIP | `none` | 通过 |
| `CS-08` | `category_sibling` | `chunk_structure` | `search_raw` | doc:RUNBOOK.md | PASS | PASS | rule(100%) | PASS | #1 | off | #1 | HIT(1/1) | IN(1/1) | SKIP | `none` | 通过 |
| `CS-09` | `category_sibling` | `chunk_structure` | `search_history` | message:msg_qa_session_turn | PASS | PASS | rule(100%) | PASS | #2 | off | #2 | HIT(1/1) | IN(1/1) | SKIP | `none` | 通过 |
| `CS-10` | `category_sibling` | `metadata_filter` | `recall` | card:fact_atlas_deadline | PASS | PASS | rule(100%) | PASS | #1 | #1(0.81) | #1 | HIT(1/1) | IN(1/1) | SKIP | `none` | 通过 |
| `CS-11` | `category_sibling` | `metadata_filter` | `recall` | card:fact_helios_py | PASS | PASS | rule(100%) | PASS | #1 | #1(0.83) | #1 | HIT(1/1) | IN(1/1) | SKIP | `none` | 通过 |
| `CS-12` | `category_sibling` | `metadata_filter` | `recall` | card:fact_vortex_db | PASS | PASS | rule(100%) | PASS | #1 | #1(0.83) | #1 | HIT(1/1) | IN(1/1) | SKIP | `none` | 通过 |
| `CS-13` | `category_sibling` | `multi_hop_assembly` | `recall` | card:fact_atlas_output_dir,card:fact_atla… | PASS | PASS | rule(100%) | PASS | #1,#3,#2 | #1(0.78),#2(0.74),#3(0.73) | #1,#2,#3 | HIT(3/3) | IN(3/3) | SKIP | `none` | 通过 |
| `CS-14` | `category_sibling` | `multi_hop_assembly` | `recall` | card:fact_vortex_backup,card:fact_vortex_… | PASS | PASS | rule(100%) | PASS | #1,#2 | #1(0.88),#2(0.77) | #1,#2 | HIT(2/2) | IN(2/2) | SKIP | `none` | 通过 |
| `CS-15` | `category_sibling` | `multi_hop_assembly` | `recall` | card:fact_helios_ci,card:pref_git_safety | PASS | PASS | rule(100%) | PASS | #1,L3常驻 | #1(0.73),L3常驻 | #1,L3常驻 | HIT(2/2) | IN(2/2) | SKIP | `none` | 通过 |
| `CS-16` | `category_sibling` | `persona_application` | `recall` | card:prof_timezone,card:prof_team | PASS | PASS | rule(100%) | PASS | L3常驻,L3常驻 | L3常驻,L3常驻 | L3常驻,L3常驻 | HIT(2/2) | IN(2/2) | SKIP | `none` | 通过 |
| `CS-17` | `category_sibling` | `persona_application` | `recall` | card:pref_report,card:pref_lang,card:exp_… | PASS | PASS | rule(100%) | PASS | L3常驻,L3常驻,#1 | L3常驻,L3常驻,#1(0.71) | L3常驻,L3常驻,#1 | HIT(3/3) | IN(3/3) | SKIP | `none` | 通过 |
| `CS-18` | `category_sibling` | `persona_application` | `recall` | card:pref_review,card:pref_git_safety,car… | PASS | PASS | rule(100%) | PASS | L3常驻,L3常驻,L3常驻 | L3常驻,L3常驻,L3常驻 | L3常驻,L3常驻,L3常驻 | HIT(3/3) | IN(3/3) | SKIP | `none` | 通过 |
| `CR-01` | `counter_regression` | `chitchat_abstention` | `recall` | (负样本) | PASS(负) | PASS(负) | rule(100%) | PASS | 负(0) | 负(0) | 负(0) | EMPTY | CLEAN | SKIP | `none` | 通过 |
| `CR-02` | `counter_regression` | `chitchat_abstention` | `recall` | (负样本) | PASS(负) | PASS(负) | rule(100%) | PASS | 负(0) | 负(0) | 负(0) | EMPTY | CLEAN | SKIP | `none` | 通过 |
| `CR-03` | `counter_regression` | `unanswerable_abstention` | `recall` | (负样本) | PASS(负) | PASS(负) | rule(100%) | PASS | 负(0) | 负(0) | 负(0) | EMPTY | CLEAN | SKIP | `none` | 通过 |
| `CR-04` | `counter_regression` | `unanswerable_abstention` | `recall` | (负样本) | PASS(负) | PASS(负) | rule(100%) | PASS | 负(0) | 负(0) | 负(0) | EMPTY | CLEAN | SKIP | `none` | 通过 |
| `CR-05` | `counter_regression` | `cross_project_isolation` | `recall` | (负样本) | PASS(负) | PASS(负) | rule(100%) | PASS | 负(8) | 负(5) | 负(8) | CLEAN | CLEAN | SKIP | `none` | 通过 |
| `CR-06` | `counter_regression` | `cross_project_isolation` | `recall` | (负样本) | PASS(负) | PASS(负) | rule(100%) | PASS | 负(6) | 负(4) | 负(6) | CLEAN | CLEAN | SKIP | `none` | 通过 |
| `CR-07` | `counter_regression` | `cross_scope_isolation` | `recall` | (负样本) | PASS(负) | PASS(负) | rule(100%) | PASS | 负(0) | 负(0) | 负(0) | EMPTY | CLEAN | SKIP | `none` | 通过 |
| `CR-08` | `counter_regression` | `deleted_disabled_guard` | `recall` | (负样本) | PASS(负) | PASS(负) | rule(100%) | PASS | 负(0) | 负(0) | 负(0) | EMPTY | CLEAN | SKIP | `none` | 通过 |
| `CR-09` | `counter_regression` | `exact_keyword_id_anchor` | `search_card` | card:fact_atlas_deadline | PASS | PASS | rule(100%) | PASS | #1 | off | #1 | HIT(1/1) | IN(1/1) | SKIP | `none` | 通过 |
| `CR-10` | `counter_regression` | `temporary_override_precedence` | `recall` | card:pref_lang | PASS | PASS | rule(100%) | PASS | L3常驻 | L3常驻 | L3常驻 | HIT(1/1) | IN(1/1) | SKIP | `none` | 通过 |
