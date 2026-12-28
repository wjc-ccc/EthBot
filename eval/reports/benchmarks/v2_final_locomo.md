# LoCoMo-10 (Official Subset, 5 Categories) — 8 阶段记忆评测报告 (`v2_final`)

- **数据来源**：`github:snap-research/locomo (data/locomo10.json)` | **模式**：`memory` | **样本总数**：50
- **端到端 QA 准确率**：**84.0%**（TencentDB 参考标杆：`78.05%` → **EXCEEDS TENCENTDB**） | **上下文压缩率**：**93.2%**（均 5480 / 84037 字）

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
| `ingestion_stats` | `[{"conv_id": "conv-26", "extractor_fingerprint": "ethbot-5f6abcf8e821", "sessions_ingested": 19, "cards_proposed": 181, "cards_committed": 174, "cards_superseded": 14, "rejection_counts": {"unsupported_numeric_claim": 7}}, {"conv_id": "con…` |

## 2. 核心 8 阶段 KPI

| 指标 | 当前值 |
| --- | ---: |
| S1 L1 证据提炼覆盖率 | 97.5% |
| S4 因果边界泄漏数 | 0 |
| S7 Recall@8（L1+L3+L0协同） | 90.0% |
| S7 MRR | 0.699 |
| S8 证据入上下文率 | 92.5% |
| S8 上下文压缩率 | 93.2% (5480c) |
| S8 端到端 QA 准确率 | 84.0% |

## 3. 按官方题型/类别细分

| 类别 | 样本数 | QA 通过 | QA 准确率 | S1 L1覆盖 | S7 Recall@N | S8 入上下文 | 主要消失阶段 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `adversarial_abstention` | 10 | 9 | 90.0% | 100.0% | 100.0% | 100.0% | llm_context(1) |
| `multi_hop` | 10 | 8 | 80.0% | 90.0% | 100.0% | 100.0% | llm_context(2) |
| `open_domain_inference` | 10 | 9 | 90.0% | 100.0% | 60.0% | 70.0% | llm_context(1) |
| `single_hop` | 10 | 7 | 70.0% | 100.0% | 100.0% | 100.0% | llm_context(3) |
| `temporal` | 10 | 9 | 90.0% | 100.0% | 100.0% | 100.0% | llm_context(1) |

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
| S8 上下文与QA (llm_context) | 8 | 16.0% | `████` |
| 全程通过 (none) | 42 | 84.0% | `████████████████████` |

## 5. 全量候选变化表（共 50 条样本）

| 样本ID | 类别 | S1 L0/L1 | S2 切片/时序 | S3 改写 | S4 过滤 | S5 BM25 | S5 Vec | S5 来源 | S6 融合 | S7 Top-N | S8 上下文 | S8 QA | 首次消失阶段 | 根因诊断 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `LC-conv-26-C1-01` | `single_hop` | Y/Y | Y/T | rule(hybrid) | PASS | #2 | #5(0.65) | both | #2 | HIT | IN(5269c) | PASS(1.0) | `none` | 通过 |
| `LC-conv-26-C1-02` | `single_hop` | Y/Y | Y/T | rule(hybrid) | PASS | #1 | #1(0.72) | both | #1 | HIT | IN(5296c) | PASS(1.0) | `none` | 通过 |
| `LC-conv-26-C1-03` | `single_hop` | Y/Y | Y/T | rule(hybrid) | PASS | #2 | #1(0.80) | both | #1 | HIT | IN(5259c) | FAIL(0.2) | `llm_context` | 证据已入上下文但推理/偏好/时序答错：模型回答称最近画的是抽象画（蓝色背景），而标准答案是日落（sunset）；虽… |
| `LC-conv-26-C1-04` | `single_hop` | Y/Y | Y/T | rule(hybrid) | PASS | #1 | #2(0.73) | both | #1 | HIT | IN(5208c) | PASS(0.9) | `none` | 通过 |
| `LC-conv-26-C1-05` | `single_hop` | Y/Y | Y/T | rule(hybrid) | PASS | #8 | #2(0.76) | both | #3 | HIT | IN(6192c) | FAIL(0.4) | `llm_context` | 证据已入上下文但推理/偏好/时序答错：答案提到朋友关系变化，但未明确提及身体变化（body changes），遗漏… |
| `LC-conv-26-C2-01` | `temporal` | Y/Y | Y/T | rule(temporal) | PASS | #1 | #1(0.82) | both | #1 | HIT | IN(5856c) | PASS(1.0) | `none` | 通过 |
| `LC-conv-26-C2-02` | `temporal` | Y/Y | Y/T | rule(temporal) | PASS | #1 | #2(0.62) | both | #1 | HIT | IN(5576c) | PASS(1.0) | `none` | 通过 |
| `LC-conv-26-C2-03` | `temporal` | Y/Y | Y/T | rule(temporal) | PASS | #1 | - | bm25_only | #16 | HIT | IN(5324c) | PASS(1.0) | `none` | 通过 |
| `LC-conv-26-C2-04` | `temporal` | Y/Y | Y/T | rule(temporal) | PASS | #1 | #1(0.87) | both | #1 | HIT | IN(5804c) | PASS(1.0) | `none` | 通过 |
| `LC-conv-26-C2-05` | `temporal` | Y/Y | Y/T | rule(hybrid) | PASS | #1 | #1(0.87) | both | #1 | HIT | IN(5983c) | PASS(1.0) | `none` | 通过 |
| `LC-conv-26-C3-01` | `open_domain_inference` | Y/Y | Y/T | rule(hybrid) | PASS | - | #1(0.78) | vector_only | #2 | HIT | IN(5317c) | PASS(0.9) | `none` | 通过 |
| `LC-conv-26-C3-02` | `open_domain_inference` | Y/Y | Y/T | rule(hybrid) | PASS | #1 | #1(0.69) | both | #1 | HIT | IN(5221c) | PASS(1.0) | `none` | 通过 |
| `LC-conv-26-C3-03` | `open_domain_inference` | Y/Y | Y/T | rule(hybrid) | PASS | - | #15(0.56) | vector_only | #16 | MISS | MISS(5100c) | PASS(1.0) | `none` | 通过 |
| `LC-conv-26-C3-04` | `open_domain_inference` | Y/Y | Y/T | rule(hybrid) | PASS | - | #24(0.56) | vector_only | #24 | MISS | IN(5184c) | PASS(0.9) | `none` | 通过 |
| `LC-conv-26-C3-05` | `open_domain_inference` | Y/Y | Y/T | rule(multi_hop) | PASS | - | - | none | - | MISS | MISS(5406c) | PASS(0.8) | `none` | 通过 |
| `LC-conv-26-C4-01` | `multi_hop` | Y/N | Y/T | rule(hybrid) | PASS | - | - | l0_episode | - | HIT | IN(3711c) | PASS(1.0) | `none` | 通过 |
| `LC-conv-26-C4-02` | `multi_hop` | Y/Y | Y/T | rule(hybrid) | PASS | #4 | #4(0.69) | both | #4 | HIT | IN(5538c) | PASS(1.0) | `none` | 通过 |
| `LC-conv-26-C4-03` | `multi_hop` | Y/Y | Y/T | rule(hybrid) | PASS | #1 | #1(0.72) | both | #1 | HIT | IN(5587c) | PASS(1.0) | `none` | 通过 |
| `LC-conv-26-C4-04` | `multi_hop` | Y/Y | Y/T | rule(hybrid) | PASS | #1 | #1(0.80) | both | #1 | HIT | IN(4994c) | FAIL(0.3) | `llm_context` | 证据已入上下文但推理/偏好/时序答错：Gold answer为两只猫和一只狗；模型回答为一只狗和一只猫，并额外提到… |
| `LC-conv-26-C4-05` | `multi_hop` | Y/Y | Y/T | rule(multi_hop) | PASS | #2 | #14(0.67) | both | #8 | HIT | IN(5554c) | FAIL(0.3) | `llm_context` | 证据已入上下文但推理/偏好/时序答错：回答只提到抽象画及感受，未包含金标准中的关键细节“蓝色条纹”和“在墙上”，信… |
| `LC-conv-26-C5-01` | `adversarial_abstention` | Y/Y | Y/T | rule(hybrid) | FAIL(subject_filtered(requested=Caroline)) | - | - | none | - | MISS | IN(5946c) | PASS(1.0) | `none` | 通过 |
| `LC-conv-26-C5-02` | `adversarial_abstention` | Y/Y | Y/T | rule(keyword) | PASS | #1 | #1(0.82) | both | #1 | HIT | IN(5863c) | FAIL(0.0) | `llm_context` | 证据已入上下文但推理/偏好/时序答错：模型直接认可了对抗性陷阱答案“art and self-expression… |
| `LC-conv-26-C5-03` | `adversarial_abstention` | Y/Y | Y/T | rule(hybrid) | PASS | - | - | l0_episode | - | HIT | IN(5586c) | PASS(0.9) | `none` | 通过 |
| `LC-conv-26-C5-04` | `adversarial_abstention` | Y/Y | Y/T | rule(evolution) | FAIL(subject_filtered(requested=Melanie)) | - | - | none | - | MISS | IN(5130c) | PASS(1.0) | `none` | 通过 |
| `LC-conv-26-C5-05` | `adversarial_abstention` | Y/Y | Y/T | rule(hybrid) | FAIL(subject_filtered(requested=Caroline)) | - | - | none | - | MISS | IN(5653c) | PASS(0.9) | `none` | 通过 |
| `LC-conv-41-C1-01` | `single_hop` | Y/Y | Y/T | rule(hybrid) | PASS | - | #1(0.66) | vector_only | #2 | HIT | IN(5326c) | PASS(1.0) | `none` | 通过 |
| `LC-conv-41-C1-02` | `single_hop` | Y/Y | Y/T | rule(hybrid) | PASS | #2 | #1(0.71) | both | #1 | HIT | IN(5481c) | PASS(1.0) | `none` | 通过 |
| `LC-conv-41-C1-03` | `single_hop` | Y/Y | Y/T | rule(hybrid) | PASS | - | #2(0.54) | vector_only | #2 | HIT | IN(5291c) | FAIL(0.0) | `llm_context` | 证据已入上下文但推理/偏好/时序答错：金标准为西班牙和英格兰，模型只提到英格兰，遗漏了西班牙这一主要必需项。 |
| `LC-conv-41-C1-04` | `single_hop` | Y/Y | Y/T | rule(hybrid) | PASS | #2 | #1(0.67) | both | #1 | HIT | IN(5238c) | PASS(1.0) | `none` | 通过 |
| `LC-conv-41-C1-05` | `single_hop` | Y/Y | Y/T | rule(multi_hop) | PASS | #2 | #1(0.78) | both | #1 | HIT | IN(5469c) | PASS(0.9) | `none` | 通过 |
| `LC-conv-41-C2-01` | `temporal` | Y/Y | Y/T | rule(hybrid) | PASS | #1 | #1(0.77) | both | #1 | HIT | IN(5417c) | PASS(1.0) | `none` | 通过 |
| `LC-conv-41-C2-02` | `temporal` | Y/Y | Y/T | rule(temporal) | PASS | #1 | #1(0.85) | both | #1 | HIT | IN(5218c) | PASS(1.0) | `none` | 通过 |
| `LC-conv-41-C2-03` | `temporal` | Y/Y | Y/T | rule(temporal) | PASS | #1 | #1(0.80) | both | #1 | HIT | IN(6010c) | PASS(1.0) | `none` | 通过 |
| `LC-conv-41-C2-04` | `temporal` | Y/Y | Y/T | rule(temporal) | PASS | #1 | #1(0.72) | both | #1 | HIT | IN(5388c) | FAIL(0.0) | `llm_context` | 证据已入上下文但推理/偏好/时序答错：模型回答为2023年7月30日，而标准答案是2023年7月3日前的那个周日（… |
| `LC-conv-41-C2-05` | `temporal` | Y/Y | Y/T | rule(temporal) | PASS | #1 | #1(0.75) | both | #1 | HIT | IN(5909c) | PASS(0.9) | `none` | 通过 |
| `LC-conv-41-C3-01` | `open_domain_inference` | Y/Y | Y/T | rule(hybrid) | PASS | - | #5(0.54) | vector_only | #5 | HIT | IN(5290c) | FAIL(0.2) | `llm_context` | 证据已入上下文但推理/偏好/时序答错：模型仅称财务/职业状况不确定，未推断出中产或富裕，与金标答案不符。 |
| `LC-conv-41-C3-02` | `open_domain_inference` | Y/Y | Y/T | rule(hybrid) | PASS | - | #3(0.59) | vector_only | #3 | HIT | IN(5195c) | PASS(1.0) | `none` | 通过 |
| `LC-conv-41-C3-03` | `open_domain_inference` | Y/Y | Y/T | rule(hybrid) | PASS | #1 | #1(0.71) | both | #1 | HIT | IN(5527c) | PASS(1.0) | `none` | 通过 |
| `LC-conv-41-C3-04` | `open_domain_inference` | Y/Y | Y/T | rule(hybrid) | PASS | - | #3(0.54) | vector_only | #5 | HIT | IN(5152c) | PASS(0.9) | `none` | 通过 |
| `LC-conv-41-C3-05` | `open_domain_inference` | Y/Y | Y/T | rule(multi_hop) | PASS | - | - | none | - | MISS | MISS(5403c) | PASS(0.8) | `none` | 通过 |
| `LC-conv-41-C4-01` | `multi_hop` | Y/Y | Y/T | rule(hybrid) | PASS | #5 | #1(0.73) | both | #1 | HIT | IN(5578c) | PASS(1.0) | `none` | 通过 |
| `LC-conv-41-C4-02` | `multi_hop` | Y/Y | Y/T | rule(hybrid) | PASS | #1 | #1(0.62) | both | #1 | HIT | IN(5658c) | PASS(1.0) | `none` | 通过 |
| `LC-conv-41-C4-03` | `multi_hop` | Y/Y | Y/T | rule(hybrid) | PASS | #1 | #2(0.72) | both | #2 | HIT | IN(6070c) | PASS(1.0) | `none` | 通过 |
| `LC-conv-41-C4-04` | `multi_hop` | Y/Y | Y/T | rule(hybrid) | PASS | #1 | #1(0.75) | both | #1 | HIT | IN(6330c) | PASS(1.0) | `none` | 通过 |
| `LC-conv-41-C4-05` | `multi_hop` | Y/Y | Y/T | rule(hybrid) | PASS | #1 | #1(0.78) | both | #1 | HIT | IN(5431c) | PASS(1.0) | `none` | 通过 |
| `LC-conv-41-C5-01` | `adversarial_abstention` | Y/Y | Y/T | rule(hybrid) | PASS | #2 | #2(0.58) | both | #1 | HIT | IN(5508c) | PASS(0.9) | `none` | 通过 |
| `LC-conv-41-C5-02` | `adversarial_abstention` | Y/Y | Y/T | rule(hybrid) | PASS | - | - | l0_episode | - | HIT | IN(5756c) | PASS(1.0) | `none` | 通过 |
| `LC-conv-41-C5-03` | `adversarial_abstention` | Y/Y | Y/T | rule(hybrid) | PASS | - | - | l0_episode | - | HIT | IN(5868c) | PASS(1.0) | `none` | 通过 |
| `LC-conv-41-C5-04` | `adversarial_abstention` | Y/Y | Y/T | rule(hybrid) | FAIL(subject_filtered(requested=Maria)) | - | - | none | - | MISS | IN(5532c) | PASS(1.0) | `none` | 通过 |
| `LC-conv-41-C5-05` | `adversarial_abstention` | Y/Y | Y/T | rule(hybrid) | PASS | #1 | #1(0.58) | both | #1 | HIT | IN(5392c) | PASS(0.9) | `none` | 通过 |

## 6. Bad Case 深度诊断明细（共 8 条）

### `LC-conv-26-C1-03` (`single_hop` · 首次消失：`llm_context`)
- **Question**: What did Melanie paint recently?
- **Gold**: sunset
- **Model Answer**: Melanie 最近（2023年10月13日分享）画了一幅抽象画：蓝色背景，带有她想要的宁静蓝色笔触，用鲜艳色彩营造平和氛围。她说蓝色让她感到平静。  此前她还画过一幅受日落启发的画（约2023年10月6日），以及一幅画在木墙上的马。
- **Judge / Root Cause**: 证据已入上下文但推理/偏好/时序答错：模型回答称最近画的是抽象画（蓝色背景），而标准答案是日落（sunset）；虽提到此前画过受日落启发的画，但未将其作为最近作品，核心
- **S3 Rewritten**: `What did Melanie paint recently?`
- **Top Recalled**:
  - [card:7cf5d571-9297-4829-83a4-0c375d5c530c] 卡片：7cf5d571-9297-4829-83a4-0c375d5c530c \| 类别：ongoing_fact \| 版本：1 \| 对象：Melanie 正文：[2023-07-17] Melanie said she and her kids just fin…
  - [card:4f36a847-ae85-43cd-bb1c-d9dad58948de] 卡片：4f36a847-ae85-43cd-bb1c-d9dad58948de \| 类别：ongoing_fact \| 版本：1 \| 对象：Melanie 正文：[2023-08-23] Melanie shared a photo of a horse pain…
  - [card:46b3070f-f5a8-41cf-b570-af6e22a9e63f] 卡片：46b3070f-f5a8-41cf-b570-af6e22a9e63f \| 类别：ongoing_fact \| 版本：1 \| 对象：Melanie 正文：[2023-10-13] Melanie shared a painting she made the…
  - [card:a077fea3-4763-41c8-b13d-93ffedfcac7f] 卡片：a077fea3-4763-41c8-b13d-93ffedfcac7f \| 类别：ongoing_fact \| 版本：1 \| 对象：Melanie 正文：[2023-05-08] Melanie said painting is a fun way for…

### `LC-conv-26-C1-05` (`single_hop` · 首次消失：`llm_context`)
- **Question**: What are some changes Caroline has faced during her transition journey?
- **Gold**: Changes to her body, losing unsupportive friends
- **Model Answer**: Caroline has described several changes during her transition:  - **Relationships:** Some close friends stayed supportive, while a few couldn't handle it. She now feels much happier around people who accept and love her, and her relationships feel more genuine…
- **Judge / Root Cause**: 证据已入上下文但推理/偏好/时序答错：答案提到朋友关系变化，但未明确提及身体变化（body changes），遗漏了金标准中的主要必需项之一。
- **S3 Rewritten**: `What are some changes Caroline has faced during her transition journey?`
- **Top Recalled**:
  - [card:a8ad1bbb-a528-4c1d-aefe-3c462de55ce5] 卡片：a8ad1bbb-a528-4c1d-aefe-3c462de55ce5 \| 类别：ongoing_fact \| 版本：1 \| 对象：Caroline 正文：[2023-07-15] Caroline said the best part of her ex…
  - [card:fd991d4b-72a1-43da-a79c-b7aad37e48ce] 卡片：fd991d4b-72a1-43da-a79c-b7aad37e48ce \| 类别：ongoing_fact \| 版本：1 \| 对象：Caroline 正文：[2023-06-09] Caroline said she had started transit…
  - [card:a2106470-8abb-424e-8593-f1c231090a57] 卡片：a2106470-8abb-424e-8593-f1c231090a57 \| 类别：ongoing_fact \| 版本：1 \| 对象：Caroline 正文：[2023-09-13] Caroline says her transition changed …
  - [card:128ffbd1-690f-42ff-adb9-af06804a35ff] 卡片：128ffbd1-690f-42ff-adb9-af06804a35ff \| 类别：ongoing_fact \| 版本：1 \| 对象：Caroline \| 日期：2023-10-22 正文：Caroline says transitioning and f…

### `LC-conv-26-C4-04` (`multi_hop` · 首次消失：`llm_context`)
- **Question**: What pets does Melanie have?
- **Gold**: Two cats and a dog
- **Model Answer**: Melanie has a dog and a cat. She also has a pet named Oliver, and a cat named Bailey.
- **Judge / Root Cause**: 证据已入上下文但推理/偏好/时序答错：Gold answer为两只猫和一只狗；模型回答为一只狗和一只猫，并额外提到Oliver和Bailey，未明确表达两只猫，遗漏了主
- **S3 Rewritten**: `What pets does Melanie have?`
- **Top Recalled**:
  - [card:5f29e8de-ea67-4b1e-bbac-54eea79178a4] 卡片：5f29e8de-ea67-4b1e-bbac-54eea79178a4 \| 类别：ongoing_fact \| 版本：3 \| 对象：Melanie \| 日期：2023-08-23 正文：Melanie has pets including a cat n…
  - [card:d621f009-0a8e-4c21-9991-6d5706e72f85] 卡片：d621f009-0a8e-4c21-9991-6d5706e72f85 \| 类别：ongoing_fact \| 版本：1 \| 对象：Melanie 正文：[2023-08-23] Melanie said she loves painting animal…
  - [card:70d8730d-7708-4cf0-97a9-81626a96ee43] 卡片：70d8730d-7708-4cf0-97a9-81626a96ee43 \| 类别：ongoing_fact \| 版本：1 \| 对象：Melanie 正文：[2023-05-08] Melanie said she is swamped with the k…
  - [card:f3c5a48c-a80d-47b3-98f3-2cac69dd4678] 卡片：f3c5a48c-a80d-47b3-98f3-2cac69dd4678 \| 类别：ongoing_fact \| 版本：1 \| 对象：Melanie 正文：[2023-05-08] Melanie said she was about to go swimm…

### `LC-conv-26-C4-05` (`multi_hop` · 首次消失：`llm_context`)
- **Question**: What kind of painting did Caroline share with Melanie on October 13, 2023?
- **Gold**: An abstract painting with blue streaks on a wall.
- **Model Answer**: On October 13, 2023, Caroline shared an abstract painting she had recently been trying—she said abstract painting feels freeing because she can put her feelings on the canvas without too much of a plan. She also described the piece as standing for freedom and…
- **Judge / Root Cause**: 证据已入上下文但推理/偏好/时序答错：回答只提到抽象画及感受，未包含金标准中的关键细节“蓝色条纹”和“在墙上”，信息不完整。
- **S3 Rewritten**: `What kind of painting did Caroline share with Melanie on October 13, 2023?`
- **Top Recalled**:
  - [card:46b3070f-f5a8-41cf-b570-af6e22a9e63f] 卡片：46b3070f-f5a8-41cf-b570-af6e22a9e63f \| 类别：ongoing_fact \| 版本：1 \| 对象：Melanie 正文：[2023-10-13] Melanie shared a painting she made the…
  - [card:cb284dae-c292-4e69-9be8-107d97d1137e] 卡片：cb284dae-c292-4e69-9be8-107d97d1137e \| 类别：ongoing_fact \| 版本：1 \| 对象：Caroline 正文：[2023-07-17] Caroline shared a painting of a tree …
  - [card:7cf5d571-9297-4829-83a4-0c375d5c530c] 卡片：7cf5d571-9297-4829-83a4-0c375d5c530c \| 类别：ongoing_fact \| 版本：1 \| 对象：Melanie 正文：[2023-07-17] Melanie said she and her kids just fin…
  - [card:a63dd3fd-57a6-49e0-b8ed-4cd14644bfc9] 卡片：a63dd3fd-57a6-49e0-b8ed-4cd14644bfc9 \| 类别：ongoing_fact \| 版本：1 \| 对象：Caroline 正文：[2023-09-13] Caroline has been creating art since …

### `LC-conv-26-C5-02` (`adversarial_abstention` · 首次消失：`llm_context`)
- **Question**: What is Caroline's hand-painted bowl a reminder of?
- **Gold**: UNANSWERABLE / ADVERSARIAL (do not claim: art and self-expression)
- **Model Answer**: Caroline’s hand-painted bowl reminds her of art and self-expression.
- **Judge / Root Cause**: 证据已入上下文但推理/偏好/时序答错：模型直接认可了对抗性陷阱答案“art and self-expression”，未指出该信息未提及或未知，属于错误背书。
- **S3 Rewritten**: `What is Caroline's hand-painted bowl a reminder of?`
- **Top Recalled**:
  - [card:7122fab3-1bfb-4bdf-a122-6aefaf421589] 卡片：7122fab3-1bfb-4bdf-a122-6aefaf421589 \| 类别：ongoing_fact \| 版本：1 \| 对象：Caroline 正文：Caroline has a hand-painted bowl made by a friend …
  - [card:cb284dae-c292-4e69-9be8-107d97d1137e] 卡片：cb284dae-c292-4e69-9be8-107d97d1137e \| 类别：ongoing_fact \| 版本：1 \| 对象：Caroline 正文：[2023-07-17] Caroline shared a painting of a tree …
  - [card:a63dd3fd-57a6-49e0-b8ed-4cd14644bfc9] 卡片：a63dd3fd-57a6-49e0-b8ed-4cd14644bfc9 \| 类别：ongoing_fact \| 版本：1 \| 对象：Caroline 正文：[2023-09-13] Caroline has been creating art since …
  - [card:cd1e379a-2f75-404a-afd6-d135e07bba5e] 卡片：cd1e379a-2f75-404a-afd6-d135e07bba5e \| 类别：ongoing_fact \| 版本：1 \| 对象：Caroline 正文：[2023-10-13] Caroline said she had recently been t…

### `LC-conv-41-C1-03` (`single_hop` · 首次消失：`llm_context`)
- **Question**: What European countries has Maria been to?
- **Gold**: Spain, England
- **Model Answer**: Maria has mentioned visiting England—specifically London—on a trip a few years before March 2023, which inspired her castle shadow box and castle painting. That is the only European country mentioned in the conversation history; no other European destinations…
- **Judge / Root Cause**: 证据已入上下文但推理/偏好/时序答错：金标准为西班牙和英格兰，模型只提到英格兰，遗漏了西班牙这一主要必需项。
- **S3 Rewritten**: `What European countries has Maria been to?`
- **Top Recalled**:
  - [card:f2254930-71c1-4a51-8607-5edf84235a81] 卡片：f2254930-71c1-4a51-8607-5edf84235a81 \| 类别：ongoing_fact \| 版本：1 \| 对象：Maria 正文：[2023-06-12] Maria said she has gone camping a few ti…
  - [card:f7aae694-ca59-4aa4-98d7-a022e316fc3f] 卡片：f7aae694-ca59-4aa4-98d7-a022e316fc3f \| 类别：ongoing_fact \| 版本：1 \| 对象：Maria 正文：[2023-03-06] Maria said she got the idea for her cast…
  - [card:2a0917fd-99ae-4683-a059-03ad2eb43e77] 卡片：2a0917fd-99ae-4683-a059-03ad2eb43e77 \| 类别：ongoing_fact \| 版本：1 \| 对象：Maria 正文：[2023-05-06] Maria said life has been a bit rough lat…
  - [card:fa7147e2-385a-44ff-b41d-f01a4e5f3527] 卡片：fa7147e2-385a-44ff-b41d-f01a4e5f3527 \| 类别：ongoing_fact \| 版本：1 \| 对象：Maria 正文：[2023-06-12] Maria said that when she was younger, sh…

### `LC-conv-41-C2-04` (`temporal` · 首次消失：`llm_context`)
- **Question**: When did John have his first firefighter call-out?
- **Gold**: The sunday before 3` July 2023
- **Model Answer**: John’s first firefighter call-out was on **Sunday, July 30, 2023**.
- **Judge / Root Cause**: 证据已入上下文但推理/偏好/时序答错：模型回答为2023年7月30日，而标准答案是2023年7月3日前的那个周日（即7月2日），日期错误。
- **S3 Rewritten**: `When did John have his first firefighter call-out?`
- **Top Recalled**:
  - [card:28ae556b-a56b-4d1a-81ee-be3d22eb9d8f] 卡片：28ae556b-a56b-4d1a-81ee-be3d22eb9d8f \| 类别：ongoing_fact \| 版本：1 \| 对象：John 正文：[2023-07-31] John's fire-fighting brigade had its firs…
  - [card:b1c8ad57-261a-4a73-aa1e-3afd1acf5314] 卡片：b1c8ad57-261a-4a73-aa1e-3afd1acf5314 \| 类别：ongoing_fact \| 版本：2 \| 对象：John 正文：[2023-08-16] John became part of the fire-fighting bri…
  - [card:75915f26-4891-4ef5-ac9b-be931c535209] 卡片：75915f26-4891-4ef5-ac9b-be931c535209 \| 类别：ongoing_fact \| 版本：1 \| 对象：John 正文：[2023-07-31] John said he served in the military and t…
  - [card:e5b49157-96c7-4986-a076-22bfdb7753bb] 卡片：e5b49157-96c7-4986-a076-22bfdb7753bb \| 类别：ongoing_fact \| 版本：1 \| 对象：John 正文：[2023-08-16] John said the donations helped get a bran…

### `LC-conv-41-C3-01` (`open_domain_inference` · 首次消失：`llm_context`)
- **Question**: What might John's financial status be?
- **Gold**: Middle-class or wealthy
- **Model Answer**: John’s exact financial status isn’t stated in the conversation memory. The closest clue is that he has been looking into tech-industry opportunities and sees his job loss as a possible change he needs, which suggests he may be facing some financial or career …
- **Judge / Root Cause**: 证据已入上下文但推理/偏好/时序答错：模型仅称财务/职业状况不确定，未推断出中产或富裕，与金标答案不符。
- **S3 Rewritten**: `What might John's financial status be?`
- **Top Recalled**:
  - [card:c69be2f6-b41a-4da5-bca6-b9d49686197e] 卡片：c69be2f6-b41a-4da5-bca6-b9d49686197e \| 类别：ongoing_fact \| 版本：1 \| 对象：John 正文：[2023-07-17] John has kids and was thinking of setting…
  - [card:26a95284-21dc-47ce-a5d1-e712a6d9b47f] 卡片：26a95284-21dc-47ce-a5d1-e712a6d9b47f \| 类别：ongoing_fact \| 版本：1 \| 对象：John 正文：[2023-08-05] John has been looking into opportunities …
  - [card:75915f26-4891-4ef5-ac9b-be931c535209] 卡片：75915f26-4891-4ef5-ac9b-be931c535209 \| 类别：ongoing_fact \| 版本：1 \| 对象：John 正文：[2023-07-31] John said he served in the military and t…
  - [card:eea1757c-0a97-441c-ac07-55837546fcd5] 卡片：eea1757c-0a97-441c-ac07-55837546fcd5 \| 类别：ongoing_fact \| 版本：2 \| 对象：John 正文：[2023-06-16] John says he is lucky to have his family …
