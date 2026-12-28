# LongMemEval (ICLR 2025 Official Subset, 6 Abilities + Abstention) — 8 阶段记忆评测报告 (`v2_final`)

- **数据来源**：`huggingface:xiaowu0162/longmemeval-cleaned (longmemeval_oracle.json + real distractor sessions)` | **模式**：`memory` | **样本总数**：36
- **端到端 QA 准确率**：**86.1%**（TencentDB 参考标杆：`80.00%` → **EXCEEDS TENCENTDB**） | **上下文压缩率**：**97.5%**（均 7438 / 297482 字）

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
| `ingestion_stats` | `[{"sessions": 82, "proposed": 374, "committed": 356, "superseded": 22, "rejection_counts": {"unsupported_numeric_claim": 13, "claim_without_source_overlap": 4, "sensitive_content": 1}, "extractor_fingerprint": "ethbot-5f6abcf8e821"}]` |

## 2. 核心 8 阶段 KPI

| 指标 | 当前值 |
| --- | ---: |
| S1 L1 证据提炼覆盖率 | 84.4% |
| S4 因果边界泄漏数 | 0 |
| S7 Recall@8（L1+L3+L0协同） | 96.9% |
| S7 MRR | 0.864 |
| S8 证据入上下文率 | 96.9% |
| S8 上下文压缩率 | 97.5% (7438c) |
| S8 端到端 QA 准确率 | 86.1% |

## 3. 按官方题型/类别细分

| 类别 | 样本数 | QA 通过 | QA 准确率 | S1 L1覆盖 | S7 Recall@N | S8 入上下文 | 主要消失阶段 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `knowledge-update` | 6 | 5 | 83.3% | 100.0% | 100.0% | 100.0% | llm_context(1) |
| `multi-session` | 6 | 5 | 83.3% | 100.0% | 100.0% | 100.0% | llm_context(1) |
| `single-session-assistant` | 6 | 5 | 83.3% | 16.7% | 83.3% | 83.3% | doc_db(1) |
| `single-session-preference` | 6 | 5 | 83.3% | 100.0% | 100.0% | 100.0% | llm_context(1) |
| `single-session-user` | 6 | 6 | 100.0% | 100.0% | 100.0% | 100.0% | 全部通过 |
| `temporal-reasoning` | 6 | 5 | 83.3% | 100.0% | 100.0% | 100.0% | llm_context(1) |

## 4. 首次消失阶段分布（Drop-Stage Histogram）

| 阶段 | 样本数 | 占比 | 分布图 |
| --- | ---: | ---: | --- |
| S1 文档/数据库 (doc_db) | 1 | 2.8% | `█` |
| S2 切片完整度 (chunk) | 0 | 0.0% | `` |
| S3 Query改写 (query_rewrite) | 0 | 0.0% | `` |
| S4 鉴权与过滤 (filter) | 0 | 0.0% | `` |
| S5 双路召回 (dual_recall) | 0 | 0.0% | `` |
| S6 融合排序 (fusion) | 0 | 0.0% | `` |
| S7 Rerank/Top-N (rerank) | 0 | 0.0% | `` |
| S8 上下文与QA (llm_context) | 4 | 11.1% | `███` |
| 全程通过 (none) | 31 | 86.1% | `█████████████████████` |

## 5. 全量候选变化表（共 36 条样本）

| 样本ID | 类别 | S1 L0/L1 | S2 切片/时序 | S3 改写 | S4 过滤 | S5 BM25 | S5 Vec | S5 来源 | S6 融合 | S7 Top-N | S8 上下文 | S8 QA | 首次消失阶段 | 根因诊断 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `LME-01` | `single-session-user` | Y/Y | Y/T | rule(hybrid) | PASS | #1 | #1(0.64) | both | #1 | HIT | IN(3383c) | PASS(1.0) | `none` | 通过 |
| `LME-02` | `single-session-user` | Y/Y | Y/T | rule(multi_hop) | PASS | #1 | #1(0.67) | pinned_l3 | #1 | HIT | IN(6154c) | PASS(1.0) | `none` | 通过 |
| `LME-03` | `single-session-user` | Y/Y | Y/T | rule(multi_hop) | PASS | - | #1(0.64) | vector_only | #1 | HIT | IN(8224c) | PASS(1.0) | `none` | 通过 |
| `LME-04` | `single-session-user` | Y/Y | Y/T | rule(hybrid) | PASS | #1 | #1(0.68) | both | #1 | HIT | IN(6948c) | PASS(1.0) | `none` | 通过 |
| `LME-05` | `single-session-user` | Y/Y | Y/T | rule(hybrid) | PASS | #3 | #1(0.62) | both | #1 | HIT | IN(7441c) | PASS(1.0) | `none` | 通过 |
| `LME-06` | `single-session-user` | Y/Y | Y/- | rule(hybrid) | PASS | - | - | n/a | - | HIT | IN(3816c) | PASS(1.0) | `none` | 通过 |
| `LME-07` | `single-session-assistant` | Y/N | Y/- | rule(hybrid) | PASS | - | - | none | - | MISS | MISS(6779c) | FAIL(0.0) | `doc_db` | S1提炼遗漏：L0→L1未抽取证据轮次且召回未覆盖L0原文 |
| `LME-08` | `single-session-assistant` | Y/Y | Y/T | rule(hybrid) | PASS | #1 | #1(0.70) | pinned_l3 | #1 | HIT | IN(7329c) | PASS(1.0) | `none` | 通过 |
| `LME-09` | `single-session-assistant` | Y/N | Y/- | rule(keyword) | PASS | - | - | l0_episode | - | HIT | IN(7289c) | PASS(1.0) | `none` | 通过 |
| `LME-10` | `single-session-assistant` | Y/N | Y/- | rule(keyword) | PASS | - | - | l0_episode | - | HIT | IN(7123c) | PASS(1.0) | `none` | 通过 |
| `LME-11` | `single-session-assistant` | Y/N | Y/T | rule(keyword) | PASS | - | - | l0_episode | - | HIT | IN(8216c) | PASS(1.0) | `none` | 通过 |
| `LME-12` | `single-session-assistant` | Y/N | Y/- | rule(hybrid) | PASS | - | - | l0_episode | - | HIT | IN(7202c) | PASS(1.0) | `none` | 通过 |
| `LME-13` | `single-session-preference` | Y/Y | Y/T | rule(hybrid) | PASS | - | - | pinned_l3 | #1 | HIT | IN(6572c) | PASS(1.0) | `none` | 通过 |
| `LME-14` | `single-session-preference` | Y/Y | Y/T | rule(hybrid) | PASS | - | - | pinned_l3 | #1 | HIT | IN(6113c) | PASS(1.0) | `none` | 通过 |
| `LME-15` | `single-session-preference` | Y/Y | Y/T | rule(hybrid) | PASS | - | #6(0.54) | vector_only | #7 | HIT | IN(7678c) | FAIL(0.0) | `llm_context` | 证据已入上下文但推理/偏好/时序答错：LongMemEval官方裁判: no |
| `LME-16` | `single-session-preference` | Y/Y | Y/T | rule(hybrid) | PASS | #2 | #1(0.58) | both | #1 | HIT | IN(7582c) | PASS(1.0) | `none` | 通过 |
| `LME-17` | `single-session-preference` | Y/Y | Y/T | rule(hybrid) | PASS | #1 | #1(0.56) | both | #1 | HIT | IN(6811c) | PASS(1.0) | `none` | 通过 |
| `LME-18` | `single-session-preference` | Y/Y | Y/T | rule(hybrid) | PASS | - | - | pinned_l3 | #1 | HIT | IN(8333c) | PASS(1.0) | `none` | 通过 |
| `LME-19` | `multi-session` | Y/Y | Y/T | rule(multi_hop) | PASS | #2 | #1(0.63) | both | #1 | HIT | IN(8053c) | FAIL(0.0) | `llm_context` | 证据已入上下文但推理/偏好/时序答错：LongMemEval官方裁判: no |
| `LME-20` | `multi-session` | Y/Y | Y/T | rule(multi_hop) | PASS | #1 | #1(0.68) | both | #1 | HIT | IN(8377c) | PASS(1.0) | `none` | 通过 |
| `LME-21` | `multi-session` | Y/Y | Y/T | rule(multi_hop) | PASS | #2 | #1(0.65) | pinned_l3 | #1 | HIT | IN(8117c) | PASS(1.0) | `none` | 通过 |
| `LME-22` | `multi-session` | Y/Y | Y/T | rule(hybrid) | PASS | #2 | #2(0.75) | both | #2 | HIT | IN(7693c) | PASS(1.0) | `none` | 通过 |
| `LME-23` | `multi-session` | Y/Y | Y/T | rule(hybrid) | PASS | #1 | #1(0.74) | pinned_l3 | #1 | HIT | IN(8424c) | PASS(1.0) | `none` | 通过 |
| `LME-24` | `multi-session` | Y/Y | Y/- | rule(multi_hop) | PASS | - | - | n/a | - | HIT | IN(8037c) | PASS(1.0) | `none` | 通过 |
| `LME-25` | `temporal-reasoning` | Y/Y | Y/T | rule(hybrid) | PASS | #1 | #1(0.70) | both | #1 | HIT | IN(7935c) | PASS(1.0) | `none` | 通过 |
| `LME-26` | `temporal-reasoning` | Y/Y | Y/T | rule(keyword) | PASS | #1 | #1(0.74) | pinned_l3 | #1 | HIT | IN(7693c) | PASS(1.0) | `none` | 通过 |
| `LME-27` | `temporal-reasoning` | Y/Y | Y/T | rule(hybrid) | PASS | #1 | #1(0.67) | both | #1 | HIT | IN(8690c) | PASS(1.0) | `none` | 通过 |
| `LME-28` | `temporal-reasoning` | Y/Y | Y/T | rule(temporal) | PASS | #2 | #3(0.51) | pinned_l3 | #1 | HIT | IN(9080c) | FAIL(0.0) | `llm_context` | 证据已入上下文但推理/偏好/时序答错：LongMemEval官方裁判: no |
| `LME-29` | `temporal-reasoning` | Y/Y | Y/T | rule(temporal) | PASS | #1 | #1(0.73) | both | #1 | HIT | IN(8225c) | PASS(1.0) | `none` | 通过 |
| `LME-30` | `temporal-reasoning` | Y/Y | Y/T | rule(hybrid) | PASS | #1 | #1(0.63) | both | #1 | HIT | IN(8227c) | PASS(1.0) | `none` | 通过 |
| `LME-31` | `knowledge-update` | Y/Y | Y/T | rule(hybrid) | PASS | #1 | #1(0.83) | both | #1 | HIT | IN(7971c) | PASS(1.0) | `none` | 通过 |
| `LME-32` | `knowledge-update` | Y/Y | Y/T | rule(keyword) | PASS | #1 | #1(0.82) | pinned_l3 | #1 | HIT | IN(8466c) | PASS(1.0) | `none` | 通过 |
| `LME-33` | `knowledge-update` | Y/Y | Y/T | rule(multi_hop) | PASS | #1 | #1(0.82) | pinned_l3 | #1 | HIT | IN(8407c) | PASS(1.0) | `none` | 通过 |
| `LME-34` | `knowledge-update` | Y/Y | Y/T | rule(multi_hop) | PASS | #1 | #1(0.84) | both | #1 | HIT | IN(8015c) | PASS(1.0) | `none` | 通过 |
| `LME-35` | `knowledge-update` | Y/Y | Y/T | rule(multi_hop) | PASS | #1 | #1(0.70) | both | #1 | HIT | IN(7237c) | FAIL(0.0) | `llm_context` | 证据已入上下文但推理/偏好/时序答错：LongMemEval官方裁判: no |
| `LME-36` | `knowledge-update` | Y/Y | Y/- | rule(multi_hop) | PASS | - | - | n/a | - | HIT | IN(6146c) | PASS(1.0) | `none` | 通过 |

## 6. Bad Case 深度诊断明细（共 5 条）

### `LME-07` (`single-session-assistant` · 首次消失：`doc_db`)
- **Question**: I'm checking our previous chat about the shift rotation sheet for GM social media agents. Can you remind me what was the rotation for Admon on a Sunday?
- **Gold**: Admon was assigned to the 8 am - 4 pm (Day Shift) on Sundays.
- **Model Answer**: I don’t have that information. The earlier shift rotation sheet used generic labels (“Agent 1” through “Agent 7”), and no agent named Admon was mentioned, so there’s no Sunday rotation assigned to Admon in our chat history.
- **Judge / Root Cause**: S1提炼遗漏：L0→L1未抽取证据轮次且召回未覆盖L0原文
- **S3 Rewritten**: `I'm checking our previous chat about the shift rotation sheet for GM social media agents. Can you remind me what was the rotation for Admon on a Sunday?`
- **Top Recalled**:
  - [card:8703f53d-7f46-4fa8-878a-bb95ddcba050] [freelance_services] The user's freelance services include web development; as of 2023-05-22, the user is considering expanding them to…
  - [card:f1b596ab-89e4-4c87-99e6-bdcec140f4a1] [professional_experience] As of 2023-05-22, the user has been working professionally for 9 years.
  - [card:49c8e6d6-d1eb-4c34-8a25-c8b40d2b3b5d] 卡片：49c8e6d6-d1eb-4c34-8a25-c8b40d2b3b5d \| 类别：ongoing_fact \| 版本：1 \| 对象：user 正文：[2023-03-26] The user has a team and planned to share …
  - [card:76169c0a-02fd-41c9-ac5e-7715ee987fb8] 卡片：76169c0a-02fd-41c9-ac5e-7715ee987fb8 \| 类别：ongoing_fact \| 版本：1 \| 对象：user 正文：[2023-05-28] The user has been trying website blockers…

### `LME-15` (`single-session-preference` · 首次消失：`llm_context`)
- **Question**: What should I serve for dinner this weekend with my homegrown ingredients?
- **Gold**: The user would prefer dinner suggestions that incorporate their homegrown cherry tomatoes and herbs like basil and mint, highlighting recipes that showcase their garden produce. They might not prefer…
- **Model Answer**: 根据你之前提到的食材，可以这样安排周末晚餐：  - **主菜：慢炖彩椒洋葱鸡肉法士达**——用你种的彩椒、洋葱，加鸡肉和法士达调味料，慢炖 6–8 小时，配玉米饼、酸奶油和莎莎酱。 - **配菜：香草炒蛋或香草蛋挞**——你最近常用罗勒和薄荷入菜，可以加进蛋料理里提味。 - **加餐/配菜：腌蛋**——用莳萝、蒜或芥末籽调味，适合当开胃小菜。  如果想吃得更丰盛，也可以做**彩椒洋葱辣肉酱（chili con carne）**，不过你之前已经做过这道，可能想换换口味。  需要说明的是，记忆里只明确提到你种了辣椒（…
- **Judge / Root Cause**: 证据已入上下文但推理/偏好/时序答错：LongMemEval官方裁判: no
- **S3 Rewritten**: `What should I serve for dinner this weekend with my homegrown ingredients?`
- **Top Recalled**:
  - [card:8703f53d-7f46-4fa8-878a-bb95ddcba050] [freelance_services] The user's freelance services include web development; as of 2023-05-22, the user is considering expanding them to…
  - [card:f1b596ab-89e4-4c87-99e6-bdcec140f4a1] [professional_experience] As of 2023-05-22, the user has been working professionally for 9 years.
  - [card:a6420e68-9717-4ff6-9f31-4cb11e9e68cc] 卡片：a6420e68-9717-4ff6-9f31-4cb11e9e68cc \| 类别：ongoing_fact \| 版本：1 \| 对象：user 正文：[2023-05-22] The user was thinking of making a slow co…
  - [card:e386ba49-bf3d-453c-bcdb-568626bbc249] 卡片：e386ba49-bf3d-453c-bcdb-568626bbc249 \| 类别：ongoing_fact \| 版本：1 \| 对象：user 正文：[2023-02-20] The user planned to volunteer at a local …

### `LME-19` (`multi-session` · 首次消失：`llm_context`)
- **Question**: How many items of clothing do I need to pick up or return from a store?
- **Gold**: 3
- **Model Answer**: 根据 2023-02-15 的对话记录，有两件衣物需要到店处理：  1. **海军蓝西装外套**——需要去取干洗好的外套。 2. **Zara 的靴子**——2 月 5 日购买后已换货，需要去取新的那一双。  **合计：2 件。**
- **Judge / Root Cause**: 证据已入上下文但推理/偏好/时序答错：LongMemEval官方裁判: no
- **S3 Rewritten**: `How many items of clothing do I need to pick up or return from a store?`
- **Top Recalled**:
  - [card:8703f53d-7f46-4fa8-878a-bb95ddcba050] [freelance_services] The user's freelance services include web development; as of 2023-05-22, the user is considering expanding them to…
  - [card:f1b596ab-89e4-4c87-99e6-bdcec140f4a1] [professional_experience] As of 2023-05-22, the user has been working professionally for 9 years.
  - [card:9f288aea-2ecb-42db-b1e0-e3a97c11ff1c] 卡片：9f288aea-2ecb-42db-b1e0-e3a97c11ff1c \| 类别：ongoing_fact \| 版本：1 \| 对象：user 正文：[2023-02-15] The user still needs to pick up dry clean…
  - [card:64e7d768-37ab-46c2-a35f-b1d4e86be5c7] 卡片：64e7d768-37ab-46c2-a35f-b1d4e86be5c7 \| 类别：ongoing_fact \| 版本：1 \| 对象：user 正文：[2023-02-15] The user recently bought new black jeans …

### `LME-28` (`temporal-reasoning` · 首次消失：`llm_context`)
- **Question**: What is the order of the six museums I visited from earliest to latest?
- **Gold**: Science Museum, Museum of Contemporary Art, Metropolitan Museum of Art, Museum of History, Modern Art Museum, Natural History Museum
- **Model Answer**: 根据记忆中的日期，六次博物馆参观按时间从早到晚为：  1. **2023-01-15** — 科学博物馆（Science Museum）的“Space Exploration”展览   2. **2023-02-15** — 历史博物馆（Museum of History）的保护实验室幕后参观   3. **2023-02-20** — 大都会艺术博物馆（Metropolitan Museum of Art）的古埃及文物展   4. **2023-03-04** — 现代艺术博物馆（Modern Art Muse…
- **Judge / Root Cause**: 证据已入上下文但推理/偏好/时序答错：LongMemEval官方裁判: no
- **S3 Rewritten**: `What is the order of the six museums I visited from earliest to latest?`
- **Top Recalled**:
  - [card:8703f53d-7f46-4fa8-878a-bb95ddcba050] [freelance_services] The user's freelance services include web development; as of 2023-05-22, the user is considering expanding them to…
  - [card:f1b596ab-89e4-4c87-99e6-bdcec140f4a1] [professional_experience] As of 2023-05-22, the user has been working professionally for 9 years.
  - [card:cba8a804-cd6b-49b4-baa1-9b189fe0b8cf] 卡片：cba8a804-cd6b-49b4-baa1-9b189fe0b8cf \| 类别：ongoing_fact \| 版本：1 \| 对象：user 正文：[2023-02-20] The user recently saw ancient Egyptian ar…
  - [card:b9ecb2b8-d291-45e2-b2fd-1c993273496c] 卡片：b9ecb2b8-d291-45e2-b2fd-1c993273496c \| 类别：ongoing_fact \| 版本：3 \| 对象：user 正文：[2023-03-04] The user recently attended a guided tour …

### `LME-35` (`knowledge-update` · 首次消失：`llm_context`)
- **Question**: How many followers do I have on Instagram now?
- **Gold**: 1300
- **Model Answer**: 根据目前记录，你最近一次提到的是 **2023 年 5 月 28 日**：当时你说 Instagram 粉丝数“接近 1300”，但还没有确认具体数字。更早当天你曾提到有 **1250 位粉丝**。  所以，我无法确认你**现在**的准确粉丝数；目前只知道截至 5 月 28 日接近 1300。
- **Judge / Root Cause**: 证据已入上下文但推理/偏好/时序答错：LongMemEval官方裁判: no
- **S3 Rewritten**: `How many followers do I have on Instagram now?`
- **Top Recalled**:
  - [card:8703f53d-7f46-4fa8-878a-bb95ddcba050] [freelance_services] The user's freelance services include web development; as of 2023-05-22, the user is considering expanding them to…
  - [card:f1b596ab-89e4-4c87-99e6-bdcec140f4a1] [professional_experience] As of 2023-05-22, the user has been working professionally for 9 years.
  - [card:dd33327a-ac84-4479-b4ed-b15303799a14] 卡片：dd33327a-ac84-4479-b4ed-b15303799a14 \| 类别：ongoing_fact \| 版本：2 \| 对象：user 正文：[2023-05-28] 用户表示自己的 Instagram 粉丝数接近 1300，但尚未确认具体数字。 引…
  - [card:235816a6-286f-4f41-b6c2-a66b142162e5] 卡片：235816a6-286f-4f41-b6c2-a66b142162e5 \| 类别：ongoing_fact \| 版本：1 \| 对象：user \| 日期：2023-05-28 正文：用户的 Instagram 受众主要来自美国、英国和澳大利亚。 引用：me…
