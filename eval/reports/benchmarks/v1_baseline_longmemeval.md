# LongMemEval (ICLR 2025 Official Subset, 6 Abilities + Abstention) — 8 阶段记忆评测报告 (`v1_baseline`)

- **数据来源**：`huggingface:xiaowu0162/longmemeval-cleaned (longmemeval_oracle.json + real distractor sessions)` | **模式**：`memory` | **样本总数**：36
- **端到端 QA 准确率**：**27.8%**（TencentDB 参考标杆：`80.00%` → **BELOW TARGET**） | **上下文压缩率**：**99.3%**（均 2090 / 297482 字）

## 1. 冻结超参数与 L0→L1 提炼统计

| 参数 | 取值 |
| --- | --- |
| `run_label` | `v1_baseline` |
| `memory_version` | `v1` |
| `rewrite_mode` | `rule` |
| `embedding_model` | `qwen3-embedding-8b` |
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
| `ingestion_stats` | `[{"sessions": 82, "proposed": 215, "committed": 87, "superseded": 1, "rejection_counts": {"claim_without_source_overlap": 106, "unsupported_numeric_claim": 29, "sensitive_content": 1}, "extractor_fingerprint": "ethbot-0e7d107df6e2"}]` |

## 2. 核心 8 阶段 KPI

| 指标 | 当前值 |
| --- | ---: |
| S1 L1 证据提炼覆盖率 | 28.1% |
| S4 因果边界泄漏数 | 0 |
| S7 Recall@5（L1+L3+L0协同） | 25.0% |
| S7 MRR | 0.219 |
| S8 证据入上下文率 | 25.0% |
| S8 上下文压缩率 | 99.3% (2090c) |
| S8 端到端 QA 准确率 | 27.8% |

## 3. 按官方题型/类别细分

| 类别 | 样本数 | QA 通过 | QA 准确率 | S1 L1覆盖 | S7 Recall@N | S8 入上下文 | 主要消失阶段 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `knowledge-update` | 6 | 3 | 50.0% | 40.0% | 40.0% | 40.0% | doc_db(3) |
| `multi-session` | 6 | 2 | 33.3% | 40.0% | 40.0% | 40.0% | doc_db(3), llm_context(1) |
| `single-session-assistant` | 6 | 1 | 16.7% | 0.0% | 0.0% | 0.0% | doc_db(5) |
| `single-session-preference` | 6 | 0 | 0.0% | 33.3% | 16.7% | 16.7% | doc_db(4), llm_context(1), dual_recall(1) |
| `single-session-user` | 6 | 3 | 50.0% | 40.0% | 40.0% | 40.0% | doc_db(3) |
| `temporal-reasoning` | 6 | 1 | 16.7% | 20.0% | 20.0% | 20.0% | doc_db(4), llm_context(1) |

## 4. 首次消失阶段分布（Drop-Stage Histogram）

| 阶段 | 样本数 | 占比 | 分布图 |
| --- | ---: | ---: | --- |
| S1 文档/数据库 (doc_db) | 22 | 61.1% | `███████████████` |
| S2 切片完整度 (chunk) | 0 | 0.0% | `` |
| S3 Query改写 (query_rewrite) | 0 | 0.0% | `` |
| S4 鉴权与过滤 (filter) | 0 | 0.0% | `` |
| S5 双路召回 (dual_recall) | 1 | 2.8% | `█` |
| S6 融合排序 (fusion) | 0 | 0.0% | `` |
| S7 Rerank/Top-N (rerank) | 0 | 0.0% | `` |
| S8 上下文与QA (llm_context) | 3 | 8.3% | `██` |
| 全程通过 (none) | 10 | 27.8% | `███████` |

## 5. 全量候选变化表（共 36 条样本）

| 样本ID | 类别 | S1 L0/L1 | S2 切片/时序 | S3 改写 | S4 过滤 | S5 BM25 | S5 Vec | S5 来源 | S6 融合 | S7 Top-N | S8 上下文 | S8 QA | 首次消失阶段 | 根因诊断 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `LME-01` | `single-session-user` | Y/Y | Y/T | rule(hybrid) | PASS | - | - | pinned_l3 | #1 | HIT | IN(1704c) | PASS(1.0) | `none` | 通过 |
| `LME-02` | `single-session-user` | Y/Y | Y/T | rule(hybrid) | PASS | #1 | #1(0.81) | both | #1 | HIT | IN(2418c) | PASS(1.0) | `none` | 通过 |
| `LME-03` | `single-session-user` | Y/N | Y/T | rule(hybrid) | PASS | - | - | none | - | MISS | MISS(1921c) | FAIL(0.0) | `doc_db` | S1提炼遗漏：L0→L1未抽取证据轮次且召回未覆盖L0原文 |
| `LME-04` | `single-session-user` | Y/N | Y/T | rule(hybrid) | PASS | - | - | none | - | MISS | MISS(2171c) | FAIL(0.0) | `doc_db` | S1提炼遗漏：L0→L1未抽取证据轮次且召回未覆盖L0原文 |
| `LME-05` | `single-session-user` | Y/N | Y/T | rule(hybrid) | PASS | - | - | none | - | MISS | MISS(1922c) | FAIL(0.0) | `doc_db` | S1提炼遗漏：L0→L1未抽取证据轮次且召回未覆盖L0原文 |
| `LME-06` | `single-session-user` | Y/Y | Y/- | rule(hybrid) | PASS | - | - | n/a | - | HIT | IN(2057c) | PASS(1.0) | `none` | 通过 |
| `LME-07` | `single-session-assistant` | Y/N | Y/- | rule(hybrid) | PASS | - | - | none | - | MISS | MISS(1921c) | FAIL(0.0) | `doc_db` | S1提炼遗漏：L0→L1未抽取证据轮次且召回未覆盖L0原文 |
| `LME-08` | `single-session-assistant` | Y/N | Y/T | rule(hybrid) | PASS | - | - | none | - | MISS | MISS(2187c) | FAIL(0.0) | `doc_db` | S1提炼遗漏：L0→L1未抽取证据轮次且召回未覆盖L0原文 |
| `LME-09` | `single-session-assistant` | Y/N | Y/- | rule(keyword) | PASS | - | - | none | - | MISS | MISS(1921c) | FAIL(0.0) | `doc_db` | S1提炼遗漏：L0→L1未抽取证据轮次且召回未覆盖L0原文 |
| `LME-10` | `single-session-assistant` | Y/N | Y/- | rule(keyword) | PASS | - | - | none | - | MISS | MISS(2410c) | FAIL(0.0) | `doc_db` | S1提炼遗漏：L0→L1未抽取证据轮次且召回未覆盖L0原文 |
| `LME-11` | `single-session-assistant` | Y/N | Y/T | rule(keyword) | PASS | - | - | none | - | MISS | MISS(2187c) | FAIL(0.0) | `doc_db` | S1提炼遗漏：L0→L1未抽取证据轮次且召回未覆盖L0原文 |
| `LME-12` | `single-session-assistant` | Y/N | Y/- | rule(hybrid) | PASS | - | - | none | - | MISS | MISS(3179c) | PASS(1.0) | `none` | 通过 |
| `LME-13` | `single-session-preference` | Y/Y | Y/T | rule(hybrid) | PASS | - | - | pinned_l3 | #1 | HIT | IN(1709c) | FAIL(0.0) | `llm_context` | 证据已入上下文但推理/偏好/时序答错：LongMemEval官方裁判: no |
| `LME-14` | `single-session-preference` | Y/N | Y/T | rule(hybrid) | PASS | - | - | none | - | MISS | MISS(1921c) | FAIL(0.0) | `doc_db` | S1提炼遗漏：L0→L1未抽取证据轮次且召回未覆盖L0原文 |
| `LME-15` | `single-session-preference` | Y/N | Y/T | rule(hybrid) | PASS | - | - | none | - | MISS | MISS(1738c) | FAIL(0.0) | `doc_db` | S1提炼遗漏：L0→L1未抽取证据轮次且召回未覆盖L0原文 |
| `LME-16` | `single-session-preference` | Y/N | Y/T | rule(hybrid) | PASS | - | - | none | - | MISS | MISS(1921c) | FAIL(0.0) | `doc_db` | S1提炼遗漏：L0→L1未抽取证据轮次且召回未覆盖L0原文 |
| `LME-17` | `single-session-preference` | Y/Y | Y/T | rule(hybrid) | PASS | - | - | none | - | MISS | MISS(1938c) | FAIL(0.0) | `dual_recall` | S5双路召回均未命中证据(BM25/向量均未召回) |
| `LME-18` | `single-session-preference` | Y/N | Y/T | rule(hybrid) | PASS | - | - | none | - | MISS | MISS(1765c) | FAIL(0.0) | `doc_db` | S1提炼遗漏：L0→L1未抽取证据轮次且召回未覆盖L0原文 |
| `LME-19` | `multi-session` | Y/N | Y/T | rule(hybrid) | PASS | - | - | none | - | MISS | MISS(1921c) | FAIL(0.0) | `doc_db` | S1提炼遗漏：L0→L1未抽取证据轮次且召回未覆盖L0原文 |
| `LME-20` | `multi-session` | Y/Y | Y/T | rule(hybrid) | PASS | - | #1(0.56) | vector_only | #2 | HIT | IN(2563c) | PASS(1.0) | `none` | 通过 |
| `LME-21` | `multi-session` | Y/Y | Y/T | rule(hybrid) | PASS | - | - | pinned_l3 | #1 | HIT | IN(1777c) | FAIL(0.0) | `llm_context` | 证据已入上下文但推理/偏好/时序答错：LongMemEval官方裁判: no |
| `LME-22` | `multi-session` | Y/N | Y/T | rule(hybrid) | PASS | - | - | none | - | MISS | MISS(2428c) | FAIL(0.0) | `doc_db` | S1提炼遗漏：L0→L1未抽取证据轮次且召回未覆盖L0原文 |
| `LME-23` | `multi-session` | Y/N | Y/T | rule(hybrid) | PASS | - | - | none | - | MISS | MISS(2121c) | FAIL(0.0) | `doc_db` | S1提炼遗漏：L0→L1未抽取证据轮次且召回未覆盖L0原文 |
| `LME-24` | `multi-session` | Y/Y | Y/- | rule(hybrid) | PASS | - | - | n/a | - | HIT | IN(2187c) | PASS(1.0) | `none` | 通过 |
| `LME-25` | `temporal-reasoning` | Y/N | Y/T | rule(hybrid) | PASS | - | - | none | - | MISS | MISS(2647c) | FAIL(0.0) | `doc_db` | S1提炼遗漏：L0→L1未抽取证据轮次且召回未覆盖L0原文 |
| `LME-26` | `temporal-reasoning` | Y/N | Y/T | rule(keyword) | PASS | - | - | none | - | MISS | MISS(1921c) | FAIL(0.0) | `doc_db` | S1提炼遗漏：L0→L1未抽取证据轮次且召回未覆盖L0原文 |
| `LME-27` | `temporal-reasoning` | Y/N | Y/T | rule(hybrid) | PASS | - | - | none | - | MISS | MISS(1915c) | FAIL(0.0) | `doc_db` | S1提炼遗漏：L0→L1未抽取证据轮次且召回未覆盖L0原文 |
| `LME-28` | `temporal-reasoning` | Y/Y | Y/T | rule(hybrid) | PASS | #2 | - | bm25_only | #2 | HIT | IN(2231c) | FAIL(0.0) | `llm_context` | 证据已入上下文但推理/偏好/时序答错：LongMemEval官方裁判: no |
| `LME-29` | `temporal-reasoning` | Y/N | Y/T | rule(hybrid) | PASS | - | - | none | - | MISS | MISS(1921c) | FAIL(0.0) | `doc_db` | S1提炼遗漏：L0→L1未抽取证据轮次且召回未覆盖L0原文 |
| `LME-30` | `temporal-reasoning` | Y/Y | Y/T | rule(hybrid) | PASS | - | - | none | - | MISS | IN(1921c) | PASS(1.0) | `none` | 通过 |
| `LME-31` | `knowledge-update` | Y/N | Y/T | rule(hybrid) | PASS | - | - | none | - | MISS | MISS(2437c) | FAIL(0.0) | `doc_db` | S1提炼遗漏：L0→L1未抽取证据轮次且召回未覆盖L0原文 |
| `LME-32` | `knowledge-update` | Y/N | Y/T | rule(keyword) | PASS | - | - | none | - | MISS | MISS(1416c) | FAIL(0.0) | `doc_db` | S1提炼遗漏：L0→L1未抽取证据轮次且召回未覆盖L0原文 |
| `LME-33` | `knowledge-update` | Y/N | Y/T | rule(hybrid) | PASS | - | - | none | - | MISS | MISS(1738c) | FAIL(0.0) | `doc_db` | S1提炼遗漏：L0→L1未抽取证据轮次且召回未覆盖L0原文 |
| `LME-34` | `knowledge-update` | Y/Y | Y/T | rule(hybrid) | PASS | #1 | #1(0.78) | pinned_l3 | #1 | HIT | IN(2964c) | PASS(1.0) | `none` | 通过 |
| `LME-35` | `knowledge-update` | Y/Y | Y/T | rule(hybrid) | PASS | #1 | #1(0.70) | pinned_l3 | #1 | HIT | IN(2379c) | PASS(1.0) | `none` | 通过 |
| `LME-36` | `knowledge-update` | Y/Y | Y/- | rule(hybrid) | PASS | - | - | n/a | - | HIT | IN(1781c) | PASS(1.0) | `none` | 通过 |

## 6. Bad Case 深度诊断明细（共 26 条）

### `LME-03` (`single-session-user` · 首次消失：`doc_db`)
- **Question**: How many amateur comedians did I watch perform at the open mic night?
- **Gold**: 10
- **Model Answer**: I don't have that information — there's nothing in our conversation history about an open mic night or how many amateur comedians you watched perform.
- **Judge / Root Cause**: S1提炼遗漏：L0→L1未抽取证据轮次且召回未覆盖L0原文
- **S3 Rewritten**: `How many amateur comedians did I watch perform at the open mic night?`
- **Top Recalled**:
  - [card:551a444e-50c2-4656-8686-966d6a8cc72e] 卡片：551a444e-50c2-4656-8686-966d6a8cc72e 类别：profile 版本：1 对象：user 正文： 用户拥有一辆2018款 Ford Mustang GT，并已改装其排气系统。 引用：message:d_dist_answer_b37…
  - [card:b06ebd85-769e-4e66-971f-6c3370c34b00] 卡片：b06ebd85-769e-4e66-971f-6c3370c34b00 类别：profile 版本：1 对象：user 正文： 用户拥有一台Anker PowerCore 20000移动电源，于购买新手机前一周在Amazon购入，计划在夏威夷旅行中用于给设备充电…
  - [card:ffbe1355-5db1-4697-8614-64f602801c9e] 卡片：ffbe1355-5db1-4697-8614-64f602801c9e 类别：profile 版本：1 对象：user 正文： 用户阅读小说和非虚构作品，近期读完《The Seven Husbands of Evelyn Hugo》《The Silent Pat…

### `LME-04` (`single-session-user` · 首次消失：`doc_db`)
- **Question**: What time do I stop checking work emails and messages?
- **Gold**: 7 pm
- **Model Answer**: I don't have that information — you haven't mentioned a time when you stop checking work emails and messages.
- **Judge / Root Cause**: S1提炼遗漏：L0→L1未抽取证据轮次且召回未覆盖L0原文
- **S3 Rewritten**: `What time do I stop checking work emails and messages?`
- **Top Recalled**:
  - [card:551a444e-50c2-4656-8686-966d6a8cc72e] 卡片：551a444e-50c2-4656-8686-966d6a8cc72e 类别：profile 版本：1 对象：user 正文： 用户拥有一辆2018款 Ford Mustang GT，并已改装其排气系统。 引用：message:d_dist_answer_b37…
  - [card:b06ebd85-769e-4e66-971f-6c3370c34b00] 卡片：b06ebd85-769e-4e66-971f-6c3370c34b00 类别：profile 版本：1 对象：user 正文： 用户拥有一台Anker PowerCore 20000移动电源，于购买新手机前一周在Amazon购入，计划在夏威夷旅行中用于给设备充电…
  - [card:860f7e8d-2b9f-4cb3-8025-7111b21c4f2f] 卡片：860f7e8d-2b9f-4cb3-8025-7111b21c4f2f 类别：ongoing_fact 版本：1 对象：user 正文： 用户希望更多学习新技能并拓展不同领域的知识，近期参加了社区中心的“Effective Time Management”工作坊…
  - [card:ffbe1355-5db1-4697-8614-64f602801c9e] 卡片：ffbe1355-5db1-4697-8614-64f602801c9e 类别：profile 版本：1 对象：user 正文： 用户阅读小说和非虚构作品，近期读完《The Seven Husbands of Evelyn Hugo》《The Silent Pat…

### `LME-05` (`single-session-user` · 首次消失：`doc_db`)
- **Question**: What book am I currently reading?
- **Gold**: The Seven Husbands of Evelyn Hugo
- **Model Answer**: I don’t have information about which book you’re currently reading. The records only show books you’ve recently finished or listened to, not a current read.
- **Judge / Root Cause**: S1提炼遗漏：L0→L1未抽取证据轮次且召回未覆盖L0原文
- **S3 Rewritten**: `What book am I currently reading?`
- **Top Recalled**:
  - [card:551a444e-50c2-4656-8686-966d6a8cc72e] 卡片：551a444e-50c2-4656-8686-966d6a8cc72e 类别：profile 版本：1 对象：user 正文： 用户拥有一辆2018款 Ford Mustang GT，并已改装其排气系统。 引用：message:d_dist_answer_b37…
  - [card:b06ebd85-769e-4e66-971f-6c3370c34b00] 卡片：b06ebd85-769e-4e66-971f-6c3370c34b00 类别：profile 版本：1 对象：user 正文： 用户拥有一台Anker PowerCore 20000移动电源，于购买新手机前一周在Amazon购入，计划在夏威夷旅行中用于给设备充电…
  - [card:ffbe1355-5db1-4697-8614-64f602801c9e] 卡片：ffbe1355-5db1-4697-8614-64f602801c9e 类别：profile 版本：1 对象：user 正文： 用户阅读小说和非虚构作品，近期读完《The Seven Husbands of Evelyn Hugo》《The Silent Pat…

### `LME-07` (`single-session-assistant` · 首次消失：`doc_db`)
- **Question**: I'm checking our previous chat about the shift rotation sheet for GM social media agents. Can you remind me what was the rotation for Admon on a Sunday?
- **Gold**: Admon was assigned to the 8 am - 4 pm (Day Shift) on Sundays.
- **Model Answer**: I don't have that information. The conversation memory available to me doesn't include any prior chat about a shift rotation sheet for GM social media agents, so I can't tell you what Admon's Sunday rotation was. If you can share the sheet or the relevant det…
- **Judge / Root Cause**: S1提炼遗漏：L0→L1未抽取证据轮次且召回未覆盖L0原文
- **S3 Rewritten**: `I'm checking our previous chat about the shift rotation sheet for GM social media agents. Can you remind me what was the rotation for Admon on a Sunday?`
- **Top Recalled**:
  - [card:551a444e-50c2-4656-8686-966d6a8cc72e] 卡片：551a444e-50c2-4656-8686-966d6a8cc72e 类别：profile 版本：1 对象：user 正文： 用户拥有一辆2018款 Ford Mustang GT，并已改装其排气系统。 引用：message:d_dist_answer_b37…
  - [card:b06ebd85-769e-4e66-971f-6c3370c34b00] 卡片：b06ebd85-769e-4e66-971f-6c3370c34b00 类别：profile 版本：1 对象：user 正文： 用户拥有一台Anker PowerCore 20000移动电源，于购买新手机前一周在Amazon购入，计划在夏威夷旅行中用于给设备充电…
  - [card:ffbe1355-5db1-4697-8614-64f602801c9e] 卡片：ffbe1355-5db1-4697-8614-64f602801c9e 类别：profile 版本：1 对象：user 正文： 用户阅读小说和非虚构作品，近期读完《The Seven Husbands of Evelyn Hugo》《The Silent Pat…

### `LME-08` (`single-session-assistant` · 首次消失：`doc_db`)
- **Question**: I wanted to check back on our previous conversation about Netflix. I mentioned that I wanted to be able to access all seasons of old shows? Do you remember what show I used as an example, the one that only had the last season available?
- **Gold**: Doc Martin
- **Model Answer**: I don’t have that information. The conversation memory available to me doesn’t include any prior Netflix discussion or the example show you mentioned.
- **Judge / Root Cause**: S1提炼遗漏：L0→L1未抽取证据轮次且召回未覆盖L0原文
- **S3 Rewritten**: `I wanted to check back on our previous conversation about Netflix. I mentioned that I wanted to be able to access all seasons of old shows? Do you remember what show I used as an …`
- **Top Recalled**:
  - [card:551a444e-50c2-4656-8686-966d6a8cc72e] 卡片：551a444e-50c2-4656-8686-966d6a8cc72e 类别：profile 版本：1 对象：user 正文： 用户拥有一辆2018款 Ford Mustang GT，并已改装其排气系统。 引用：message:d_dist_answer_b37…
  - [card:b06ebd85-769e-4e66-971f-6c3370c34b00] 卡片：b06ebd85-769e-4e66-971f-6c3370c34b00 类别：profile 版本：1 对象：user 正文： 用户拥有一台Anker PowerCore 20000移动电源，于购买新手机前一周在Amazon购入，计划在夏威夷旅行中用于给设备充电…
  - [card:ffbe1355-5db1-4697-8614-64f602801c9e] 卡片：ffbe1355-5db1-4697-8614-64f602801c9e 类别：profile 版本：1 对象：user 正文： 用户阅读小说和非虚构作品，近期读完《The Seven Husbands of Evelyn Hugo》《The Silent Pat…
  - [card:00010dbf-5fb0-4058-b350-c4df696ea61f] 卡片：00010dbf-5fb0-4058-b350-c4df696ea61f 类别：ongoing_fact 版本：1 对象：user 正文： 用户决定选择HP Pavilion 24-inch All-in-One Desktop，看重其1 TB SSD、Intel…

### `LME-09` (`single-session-assistant` · 首次消失：`doc_db`)
- **Question**: I was thinking about our previous conversation about data privacy and security. You mentioned that companies use two-factor authentication to enhance security. Can you remind me what kind of two-factor authentication methods you were refer…
- **Gold**: I mentioned biometric authentication or one-time passwords (OTP) as examples of two-factor authentication methods.
- **Model Answer**: I don't have a record of that earlier conversation about data privacy and security, so I can't tell you which specific two-factor authentication methods I mentioned. The memory available to me doesn't include any details from that discussion.  If you'd like, …
- **Judge / Root Cause**: S1提炼遗漏：L0→L1未抽取证据轮次且召回未覆盖L0原文
- **S3 Rewritten**: `I was thinking about our previous conversation about data privacy and security. You mentioned that companies use two-factor authentication to enhance security. Can you remind me w…`
- **Top Recalled**:
  - [card:551a444e-50c2-4656-8686-966d6a8cc72e] 卡片：551a444e-50c2-4656-8686-966d6a8cc72e 类别：profile 版本：1 对象：user 正文： 用户拥有一辆2018款 Ford Mustang GT，并已改装其排气系统。 引用：message:d_dist_answer_b37…
  - [card:b06ebd85-769e-4e66-971f-6c3370c34b00] 卡片：b06ebd85-769e-4e66-971f-6c3370c34b00 类别：profile 版本：1 对象：user 正文： 用户拥有一台Anker PowerCore 20000移动电源，于购买新手机前一周在Amazon购入，计划在夏威夷旅行中用于给设备充电…
  - [card:ffbe1355-5db1-4697-8614-64f602801c9e] 卡片：ffbe1355-5db1-4697-8614-64f602801c9e 类别：profile 版本：1 对象：user 正文： 用户阅读小说和非虚构作品，近期读完《The Seven Husbands of Evelyn Hugo》《The Silent Pat…

### `LME-10` (`single-session-assistant` · 首次消失：`doc_db`)
- **Question**: I was going through our previous conversation about atmospheric correction methods, and I wanted to confirm - you mentioned that 6S, MAJA, and Sen2Cor are all algorithms for atmospheric correction of remote sensing images. Can you remind m…
- **Gold**: The 6S algorithm is implemented in the SIAC_GEE tool.
- **Model Answer**: I don't have that information. The conversation memory available to me doesn't include any prior discussion of atmospheric correction methods, 6S, MAJA, Sen2Cor, or the SIAC_GEE tool, so I can't confirm which algorithm is implemented in SIAC_GEE. If you can p…
- **Judge / Root Cause**: S1提炼遗漏：L0→L1未抽取证据轮次且召回未覆盖L0原文
- **S3 Rewritten**: `I was going through our previous conversation about atmospheric correction methods, and I wanted to confirm - you mentioned that 6S, MAJA, and Sen2Cor are all algorithms for atmos…`
- **Top Recalled**:
  - [card:551a444e-50c2-4656-8686-966d6a8cc72e] 卡片：551a444e-50c2-4656-8686-966d6a8cc72e 类别：profile 版本：1 对象：user 正文： 用户拥有一辆2018款 Ford Mustang GT，并已改装其排气系统。 引用：message:d_dist_answer_b37…
  - [card:b06ebd85-769e-4e66-971f-6c3370c34b00] 卡片：b06ebd85-769e-4e66-971f-6c3370c34b00 类别：profile 版本：1 对象：user 正文： 用户拥有一台Anker PowerCore 20000移动电源，于购买新手机前一周在Amazon购入，计划在夏威夷旅行中用于给设备充电…
  - [card:ffbe1355-5db1-4697-8614-64f602801c9e] 卡片：ffbe1355-5db1-4697-8614-64f602801c9e 类别：profile 版本：1 对象：user 正文： 用户阅读小说和非虚构作品，近期读完《The Seven Husbands of Evelyn Hugo》《The Silent Pat…
  - [card:00010dbf-5fb0-4058-b350-c4df696ea61f] 卡片：00010dbf-5fb0-4058-b350-c4df696ea61f 类别：ongoing_fact 版本：1 对象：user 正文： 用户决定选择HP Pavilion 24-inch All-in-One Desktop，看重其1 TB SSD、Intel…

### `LME-11` (`single-session-assistant` · 首次消失：`doc_db`)
- **Question**: I'm looking back at our previous chat about the DHL Wellness Retreats campaign. Can you remind me how much was allocated for influencer marketing in the campaign plan?
- **Gold**: $2,000
- **Model Answer**: I don’t have that information. The conversation memory available to me doesn’t include any details about a DHL Wellness Retreats campaign or its influencer marketing budget.
- **Judge / Root Cause**: S1提炼遗漏：L0→L1未抽取证据轮次且召回未覆盖L0原文
- **S3 Rewritten**: `I'm looking back at our previous chat about the DHL Wellness Retreats campaign. Can you remind me how much was allocated for influencer marketing in the campaign plan?`
- **Top Recalled**:
  - [card:551a444e-50c2-4656-8686-966d6a8cc72e] 卡片：551a444e-50c2-4656-8686-966d6a8cc72e 类别：profile 版本：1 对象：user 正文： 用户拥有一辆2018款 Ford Mustang GT，并已改装其排气系统。 引用：message:d_dist_answer_b37…
  - [card:b06ebd85-769e-4e66-971f-6c3370c34b00] 卡片：b06ebd85-769e-4e66-971f-6c3370c34b00 类别：profile 版本：1 对象：user 正文： 用户拥有一台Anker PowerCore 20000移动电源，于购买新手机前一周在Amazon购入，计划在夏威夷旅行中用于给设备充电…
  - [card:ffbe1355-5db1-4697-8614-64f602801c9e] 卡片：ffbe1355-5db1-4697-8614-64f602801c9e 类别：profile 版本：1 对象：user 正文： 用户阅读小说和非虚构作品，近期读完《The Seven Husbands of Evelyn Hugo》《The Silent Pat…
  - [card:00010dbf-5fb0-4058-b350-c4df696ea61f] 卡片：00010dbf-5fb0-4058-b350-c4df696ea61f 类别：ongoing_fact 版本：1 对象：user 正文： 用户决定选择HP Pavilion 24-inch All-in-One Desktop，看重其1 TB SSD、Intel…

### `LME-13` (`single-session-preference` · 首次消失：`llm_context`)
- **Question**: Can you recommend some resources where I can learn more about video editing?
- **Gold**: The user would prefer responses that suggest resources specifically tailored to Adobe Premiere Pro, especially those that delve into its advanced settings. They might not prefer general video editing…
- **Model Answer**: I don't have any information about specific video editing learning resources from our past conversations, so I can't recommend any based on your history.  What I do know is that you edit video with iMovie and Adobe Premiere Elements and don't do advanced edit…
- **Judge / Root Cause**: 证据已入上下文但推理/偏好/时序答错：LongMemEval官方裁判: no
- **S3 Rewritten**: `Can you recommend some resources where I can learn more about video editing?`
- **Top Recalled**:
  - [card:551a444e-50c2-4656-8686-966d6a8cc72e] 卡片：551a444e-50c2-4656-8686-966d6a8cc72e 类别：profile 版本：1 对象：user 正文： 用户拥有一辆2018款 Ford Mustang GT，并已改装其排气系统。 引用：message:d_dist_answer_b37…
  - [card:6f286423-c150-4e76-b259-81caa351a61c] 卡片：6f286423-c150-4e76-b259-81caa351a61c 类别：profile 版本：1 对象：user 正文： 用户使用 Adobe Premiere Pro 进行视频剪辑，并喜欢使用该软件。 引用：message:LME-13_answer_e…
  - [card:4c0e2f17-7d3c-4ccc-9af9-7f10f4ab9877] 卡片：4c0e2f17-7d3c-4ccc-9af9-7f10f4ab9877 类别：ongoing_fact 版本：1 对象：user 正文： 用户进行视频编辑时只使用iMovie和Adobe Premiere Elements，不涉及高级编辑。 引用：message…

### `LME-14` (`single-session-preference` · 首次消失：`doc_db`)
- **Question**: Can you recommend a show or movie for me to watch tonight?
- **Gold**: The user would prefer recommendations for stand-up comedy specials on Netflix, especially those that are known for their storytelling. They may not prefer recommendations for other genres or platform…
- **Model Answer**: I don't have any information about your TV or movie preferences from our past conversations, so I can't make a personalized recommendation. If you tell me what genres you enjoy (or what you're in the mood for tonight), I can suggest something.
- **Judge / Root Cause**: S1提炼遗漏：L0→L1未抽取证据轮次且召回未覆盖L0原文
- **S3 Rewritten**: `Can you recommend a show or movie for me to watch tonight?`
- **Top Recalled**:
  - [card:551a444e-50c2-4656-8686-966d6a8cc72e] 卡片：551a444e-50c2-4656-8686-966d6a8cc72e 类别：profile 版本：1 对象：user 正文： 用户拥有一辆2018款 Ford Mustang GT，并已改装其排气系统。 引用：message:d_dist_answer_b37…
  - [card:b06ebd85-769e-4e66-971f-6c3370c34b00] 卡片：b06ebd85-769e-4e66-971f-6c3370c34b00 类别：profile 版本：1 对象：user 正文： 用户拥有一台Anker PowerCore 20000移动电源，于购买新手机前一周在Amazon购入，计划在夏威夷旅行中用于给设备充电…
  - [card:ffbe1355-5db1-4697-8614-64f602801c9e] 卡片：ffbe1355-5db1-4697-8614-64f602801c9e 类别：profile 版本：1 对象：user 正文： 用户阅读小说和非虚构作品，近期读完《The Seven Husbands of Evelyn Hugo》《The Silent Pat…

### `LME-15` (`single-session-preference` · 首次消失：`doc_db`)
- **Question**: What should I serve for dinner this weekend with my homegrown ingredients?
- **Gold**: The user would prefer dinner suggestions that incorporate their homegrown cherry tomatoes and herbs like basil and mint, highlighting recipes that showcase their garden produce. They might not prefer…
- **Model Answer**: I don’t have any information about what homegrown ingredients you have, so I can’t suggest a specific dinner. If you tell me what you’ve grown (or harvested), I can help you plan a weekend meal around it.
- **Judge / Root Cause**: S1提炼遗漏：L0→L1未抽取证据轮次且召回未覆盖L0原文
- **S3 Rewritten**: `What should I serve for dinner this weekend with my homegrown ingredients?`
- **Top Recalled**:
  - [card:551a444e-50c2-4656-8686-966d6a8cc72e] 卡片：551a444e-50c2-4656-8686-966d6a8cc72e 类别：profile 版本：1 对象：user 正文： 用户拥有一辆2018款 Ford Mustang GT，并已改装其排气系统。 引用：message:d_dist_answer_b37…
  - [card:b06ebd85-769e-4e66-971f-6c3370c34b00] 卡片：b06ebd85-769e-4e66-971f-6c3370c34b00 类别：profile 版本：1 对象：user 正文： 用户拥有一台Anker PowerCore 20000移动电源，于购买新手机前一周在Amazon购入，计划在夏威夷旅行中用于给设备充电…
  - [card:70d2aaf9-cf40-493c-8b4d-73b5fcb0780e] 卡片：70d2aaf9-cf40-493c-8b4d-73b5fcb0780e 类别：profile 版本：1 对象：user 正文： 用户自认不太擅长使用工具（not exactly handy with tools），因此关注安装是否容易上手。 引用：message…

### `LME-16` (`single-session-preference` · 首次消失：`doc_db`)
- **Question**: I'm thinking of inviting my colleagues over for a small gathering. Any tips on what to bake?
- **Gold**: The user would prefer baking suggestions that take into account their previous success with the lemon poppyseed cake, such as variations of that recipe or other desserts that share similar qualities.…
- **Model Answer**: I don't have any information from our past conversations about your baking preferences, dietary restrictions, or what you've baked before, so I can't tailor suggestions to your taste. That said, here are some crowd-friendly ideas for a small colleague gatheri…
- **Judge / Root Cause**: S1提炼遗漏：L0→L1未抽取证据轮次且召回未覆盖L0原文
- **S3 Rewritten**: `I'm thinking of inviting my colleagues over for a small gathering. Any tips on what to bake?`
- **Top Recalled**:
  - [card:551a444e-50c2-4656-8686-966d6a8cc72e] 卡片：551a444e-50c2-4656-8686-966d6a8cc72e 类别：profile 版本：1 对象：user 正文： 用户拥有一辆2018款 Ford Mustang GT，并已改装其排气系统。 引用：message:d_dist_answer_b37…
  - [card:b06ebd85-769e-4e66-971f-6c3370c34b00] 卡片：b06ebd85-769e-4e66-971f-6c3370c34b00 类别：profile 版本：1 对象：user 正文： 用户拥有一台Anker PowerCore 20000移动电源，于购买新手机前一周在Amazon购入，计划在夏威夷旅行中用于给设备充电…
  - [card:ffbe1355-5db1-4697-8614-64f602801c9e] 卡片：ffbe1355-5db1-4697-8614-64f602801c9e 类别：profile 版本：1 对象：user 正文： 用户阅读小说和非虚构作品，近期读完《The Seven Husbands of Evelyn Hugo》《The Silent Pat…

### `LME-17` (`single-session-preference` · 首次消失：`dual_recall`)
- **Question**: I've been feeling nostalgic lately. Do you think it would be a good idea to attend my high school reunion?
- **Gold**: The user would prefer responses that draw upon their personal experiences and memories, specifically their positive high school experiences such as being part of the debate team and taking advanced p…
- **Model Answer**: I don’t have any information about your high school, classmates, or reunion plans, so I can’t say whether attending would be a good fit for you. If you’re feeling nostalgic, it could be worth going if you’re curious about old friends and comfortable with the …
- **Judge / Root Cause**: S5双路召回均未命中证据(BM25/向量均未召回)
- **S3 Rewritten**: `I've been feeling nostalgic lately. Do you think it would be a good idea to attend my high school reunion?`
- **Top Recalled**:
  - [card:551a444e-50c2-4656-8686-966d6a8cc72e] 卡片：551a444e-50c2-4656-8686-966d6a8cc72e 类别：profile 版本：1 对象：user 正文： 用户拥有一辆2018款 Ford Mustang GT，并已改装其排气系统。 引用：message:d_dist_answer_b37…
  - [card:f3be9446-aedc-46ae-82ee-360ebabdfd47] 卡片：f3be9446-aedc-46ae-82ee-360ebabdfd47 类别：profile 版本：1 对象：user 正文： 用户已修过 Python 编程和数据可视化方面的在线认证课程，并阅读过机器学习和人工智能相关书籍。 引用：message:LME-17…
  - [card:ffbe1355-5db1-4697-8614-64f602801c9e] 卡片：ffbe1355-5db1-4697-8614-64f602801c9e 类别：profile 版本：1 对象：user 正文： 用户阅读小说和非虚构作品，近期读完《The Seven Husbands of Evelyn Hugo》《The Silent Pat…

### `LME-18` (`single-session-preference` · 首次消失：`doc_db`)
- **Question**: I've got some free time tonight, any documentary recommendations?
- **Gold**: The user would prefer documentary recommendations that are similar in style and theme to 'Our Planet', 'Free Solo', and 'Tiger King', which they have previously enjoyed. They might not prefer recomme…
- **Model Answer**: I don't have any record of your documentary preferences or past documentary recommendations, so I can't tailor suggestions from memory. What I do know is that you enjoy learning new skills and broadening your knowledge — you recently found the community cente…
- **Judge / Root Cause**: S1提炼遗漏：L0→L1未抽取证据轮次且召回未覆盖L0原文
- **S3 Rewritten**: `I've got some free time tonight, any documentary recommendations?`
- **Top Recalled**:
  - [card:551a444e-50c2-4656-8686-966d6a8cc72e] 卡片：551a444e-50c2-4656-8686-966d6a8cc72e 类别：profile 版本：1 对象：user 正文： 用户拥有一辆2018款 Ford Mustang GT，并已改装其排气系统。 引用：message:d_dist_answer_b37…
  - [card:b06ebd85-769e-4e66-971f-6c3370c34b00] 卡片：b06ebd85-769e-4e66-971f-6c3370c34b00 类别：profile 版本：1 对象：user 正文： 用户拥有一台Anker PowerCore 20000移动电源，于购买新手机前一周在Amazon购入，计划在夏威夷旅行中用于给设备充电…
  - [card:860f7e8d-2b9f-4cb3-8025-7111b21c4f2f] 卡片：860f7e8d-2b9f-4cb3-8025-7111b21c4f2f 类别：ongoing_fact 版本：1 对象：user 正文： 用户希望更多学习新技能并拓展不同领域的知识，近期参加了社区中心的“Effective Time Management”工作坊…

### `LME-19` (`multi-session` · 首次消失：`doc_db`)
- **Question**: How many items of clothing do I need to pick up or return from a store?
- **Gold**: 3
- **Model Answer**: I don't have that information. Nothing in our conversation history mentions clothing items you need to pick up or return from a store.
- **Judge / Root Cause**: S1提炼遗漏：L0→L1未抽取证据轮次且召回未覆盖L0原文
- **S3 Rewritten**: `How many items of clothing do I need to pick up or return from a store?`
- **Top Recalled**:
  - [card:551a444e-50c2-4656-8686-966d6a8cc72e] 卡片：551a444e-50c2-4656-8686-966d6a8cc72e 类别：profile 版本：1 对象：user 正文： 用户拥有一辆2018款 Ford Mustang GT，并已改装其排气系统。 引用：message:d_dist_answer_b37…
  - [card:b06ebd85-769e-4e66-971f-6c3370c34b00] 卡片：b06ebd85-769e-4e66-971f-6c3370c34b00 类别：profile 版本：1 对象：user 正文： 用户拥有一台Anker PowerCore 20000移动电源，于购买新手机前一周在Amazon购入，计划在夏威夷旅行中用于给设备充电…
  - [card:ffbe1355-5db1-4697-8614-64f602801c9e] 卡片：ffbe1355-5db1-4697-8614-64f602801c9e 类别：profile 版本：1 对象：user 正文： 用户阅读小说和非虚构作品，近期读完《The Seven Husbands of Evelyn Hugo》《The Silent Pat…

### `LME-21` (`multi-session` · 首次消失：`llm_context`)
- **Question**: How many rare items do I have in total?
- **Gold**: 99
- **Model Answer**: You have 5 rare items in total — a small collection of valuable rare books, including a recently acquired first edition of *To Kill a Mockingbird*.
- **Judge / Root Cause**: 证据已入上下文但推理/偏好/时序答错：LongMemEval官方裁判: no
- **S3 Rewritten**: `How many rare items do I have in total?`
- **Top Recalled**:
  - [card:551a444e-50c2-4656-8686-966d6a8cc72e] 卡片：551a444e-50c2-4656-8686-966d6a8cc72e 类别：profile 版本：1 对象：user 正文： 用户拥有一辆2018款 Ford Mustang GT，并已改装其排气系统。 引用：message:d_dist_answer_b37…
  - [card:9b69e5a2-30a8-491e-af16-af4d4fe9d397] 卡片：9b69e5a2-30a8-491e-af16-af4d4fe9d397 类别：profile 版本：1 对象：user 正文： 用户长期收藏珍稀书籍，目前拥有一小批共5本有价值的珍稀书，其中包括新近购得的《To Kill a Mockingbird》初版。 引用…
  - [card:00010dbf-5fb0-4058-b350-c4df696ea61f] 卡片：00010dbf-5fb0-4058-b350-c4df696ea61f 类别：ongoing_fact 版本：1 对象：user 正文： 用户决定选择HP Pavilion 24-inch All-in-One Desktop，看重其1 TB SSD、Intel…

### `LME-22` (`multi-session` · 首次消失：`doc_db`)
- **Question**: What was the total number of people reached by my Facebook ad campaign and Instagram influencer collaboration?
- **Gold**: 12,000
- **Model Answer**: I don't have that information. The available memory mentions your plan to build a Facebook custom audience from website traffic and your interest in the Facebook Pixel setup process, but it doesn't include any reach numbers for a Facebook ad campaign or an In…
- **Judge / Root Cause**: S1提炼遗漏：L0→L1未抽取证据轮次且召回未覆盖L0原文
- **S3 Rewritten**: `What was the total number of people reached by my Facebook ad campaign and Instagram influencer collaboration?`
- **Top Recalled**:
  - [card:551a444e-50c2-4656-8686-966d6a8cc72e] 卡片：551a444e-50c2-4656-8686-966d6a8cc72e 类别：profile 版本：1 对象：user 正文： 用户拥有一辆2018款 Ford Mustang GT，并已改装其排气系统。 引用：message:d_dist_answer_b37…
  - [card:954f4460-e7a6-4770-a1e0-0fbfd2f8beec] 卡片：954f4460-e7a6-4770-a1e0-0fbfd2f8beec 类别：profile 版本：1 对象：user 正文： 用户经营手工珠宝（handmade jewelry）产品，目标受众是对独特配饰感兴趣的年轻人。 引用：message:LME-22_a…
  - [card:e0c0ac4c-f1ec-4a18-90cd-f61d61342f37] 卡片：e0c0ac4c-f1ec-4a18-90cd-f61d61342f37 类别：ongoing_fact 版本：1 对象：Facebook广告投放 正文： 用户计划基于网站流量创建Facebook自定义受众，并希望了解Facebook Pixel的设置流程。 引用…
  - [card:ffbe1355-5db1-4697-8614-64f602801c9e] 卡片：ffbe1355-5db1-4697-8614-64f602801c9e 类别：profile 版本：1 对象：user 正文： 用户阅读小说和非虚构作品，近期读完《The Seven Husbands of Evelyn Hugo》《The Silent Pat…

### `LME-23` (`multi-session` · 首次消失：`doc_db`)
- **Question**: How much did I save on the Jimmy Choo heels?
- **Gold**: $300
- **Model Answer**: I don't have that information — there's nothing in our conversation history about Jimmy Choo heels or any savings on them.
- **Judge / Root Cause**: S1提炼遗漏：L0→L1未抽取证据轮次且召回未覆盖L0原文
- **S3 Rewritten**: `How much did I save on the Jimmy Choo heels?`
- **Top Recalled**:
  - [card:551a444e-50c2-4656-8686-966d6a8cc72e] 卡片：551a444e-50c2-4656-8686-966d6a8cc72e 类别：profile 版本：1 对象：user 正文： 用户拥有一辆2018款 Ford Mustang GT，并已改装其排气系统。 引用：message:d_dist_answer_b37…
  - [card:b06ebd85-769e-4e66-971f-6c3370c34b00] 卡片：b06ebd85-769e-4e66-971f-6c3370c34b00 类别：profile 版本：1 对象：user 正文： 用户拥有一台Anker PowerCore 20000移动电源，于购买新手机前一周在Amazon购入，计划在夏威夷旅行中用于给设备充电…
  - [card:50343b73-da09-430e-b4f3-14cf92457d95] 卡片：50343b73-da09-430e-b4f3-14cf92457d95 类别：ongoing_fact 版本：1 对象：user 正文： 用户近期购买了一只 Chanel 包，并将其视为可长期使用的经典款。 引用：message:LME-23_answer_de…
  - [card:ffbe1355-5db1-4697-8614-64f602801c9e] 卡片：ffbe1355-5db1-4697-8614-64f602801c9e 类别：profile 版本：1 对象：user 正文： 用户阅读小说和非虚构作品，近期读完《The Seven Husbands of Evelyn Hugo》《The Silent Pat…

### `LME-25` (`temporal-reasoning` · 首次消失：`doc_db`)
- **Question**: What was the first issue I had with my new car after its first service?
- **Gold**: GPS system not functioning correctly
- **Model Answer**: I don’t have that information. The available memory mentions your car (a Toyota Corolla) and that you’re not very handy with tools, but it doesn’t include anything about a first issue after the car’s first service.
- **Judge / Root Cause**: S1提炼遗漏：L0→L1未抽取证据轮次且召回未覆盖L0原文
- **S3 Rewritten**: `What was the first issue I had with my new car after its first service?`
- **Top Recalled**:
  - [card:551a444e-50c2-4656-8686-966d6a8cc72e] 卡片：551a444e-50c2-4656-8686-966d6a8cc72e 类别：profile 版本：2 对象：user 正文： 用户拥有一辆2018款 Ford Mustang GT，并已改装其排气系统。 引用：message:d_dist_answer_b37…
  - [card:b06ebd85-769e-4e66-971f-6c3370c34b00] 卡片：b06ebd85-769e-4e66-971f-6c3370c34b00 类别：profile 版本：1 对象：user 正文： 用户拥有一台Anker PowerCore 20000移动电源，于购买新手机前一周在Amazon购入，计划在夏威夷旅行中用于给设备充电…
  - [card:251c5297-2e58-4611-8b2c-7b2a75782e0f] 卡片：251c5297-2e58-4611-8b2c-7b2a75782e0f 类别：profile 版本：1 对象：user 正文： 用户的车是 Toyota Corolla。 引用：message:d_dist_answer_b535969f_2_m2
  - [card:ffbe1355-5db1-4697-8614-64f602801c9e] 卡片：ffbe1355-5db1-4697-8614-64f602801c9e 类别：profile 版本：1 对象：user 正文： 用户阅读小说和非虚构作品，近期读完《The Seven Husbands of Evelyn Hugo》《The Silent Pat…

### `LME-26` (`temporal-reasoning` · 首次消失：`doc_db`)
- **Question**: How long had I been watching stand-up comedy specials regularly when I attended the open mic night at the local comedy club?
- **Gold**: 2 months
- **Model Answer**: I don't have that information. The conversation memory doesn't include anything about when you started watching stand-up comedy specials regularly or when you attended the open mic night at the local comedy club.
- **Judge / Root Cause**: S1提炼遗漏：L0→L1未抽取证据轮次且召回未覆盖L0原文
- **S3 Rewritten**: `How long had I been watching stand-up comedy specials regularly when I attended the open mic night at the local comedy club?`
- **Top Recalled**:
  - [card:551a444e-50c2-4656-8686-966d6a8cc72e] 卡片：551a444e-50c2-4656-8686-966d6a8cc72e 类别：profile 版本：1 对象：user 正文： 用户拥有一辆2018款 Ford Mustang GT，并已改装其排气系统。 引用：message:d_dist_answer_b37…
  - [card:b06ebd85-769e-4e66-971f-6c3370c34b00] 卡片：b06ebd85-769e-4e66-971f-6c3370c34b00 类别：profile 版本：1 对象：user 正文： 用户拥有一台Anker PowerCore 20000移动电源，于购买新手机前一周在Amazon购入，计划在夏威夷旅行中用于给设备充电…
  - [card:ffbe1355-5db1-4697-8614-64f602801c9e] 卡片：ffbe1355-5db1-4697-8614-64f602801c9e 类别：profile 版本：1 对象：user 正文： 用户阅读小说和非虚构作品，近期读完《The Seven Husbands of Evelyn Hugo》《The Silent Pat…

### `LME-27` (`temporal-reasoning` · 首次消失：`doc_db`)
- **Question**: Which event happened first, my attendance at a cultural festival or the start of my Spanish classes?
- **Gold**: Spanish classes
- **Model Answer**: I don’t have any record of either your attendance at a cultural festival or the start of your Spanish classes, so I can’t determine which happened first.
- **Judge / Root Cause**: S1提炼遗漏：L0→L1未抽取证据轮次且召回未覆盖L0原文
- **S3 Rewritten**: `Which event happened first, my attendance at a cultural festival or the start of my Spanish classes?`
- **Top Recalled**:
  - [card:551a444e-50c2-4656-8686-966d6a8cc72e] 卡片：551a444e-50c2-4656-8686-966d6a8cc72e 类别：profile 版本：1 对象：user 正文： 用户拥有一辆2018款 Ford Mustang GT，并已改装其排气系统。 引用：message:d_dist_answer_b37…
  - [card:db1c783b-12d4-45a3-a2e5-e5053dd77566] 卡片：db1c783b-12d4-45a3-a2e5-e5053dd77566 类别：profile 版本：1 对象：user 正文： 用户有一位姑祖母（great-aunt）在二战期间出生于德国，后作为难民被安置到美国；用户希望了解她的经历及当时的难民流程。 引用：m…
  - [card:ffbe1355-5db1-4697-8614-64f602801c9e] 卡片：ffbe1355-5db1-4697-8614-64f602801c9e 类别：profile 版本：1 对象：user 正文： 用户阅读小说和非虚构作品，近期读完《The Seven Husbands of Evelyn Hugo》《The Silent Pat…

### `LME-28` (`temporal-reasoning` · 首次消失：`llm_context`)
- **Question**: What is the order of the six museums I visited from earliest to latest?
- **Gold**: Science Museum, Museum of Contemporary Art, Metropolitan Museum of Art, Museum of History, Modern Art Museum, Natural History Museum
- **Model Answer**: I don’t have that information. The conversation memory provided doesn’t mention any museum visits or their order.
- **Judge / Root Cause**: 证据已入上下文但推理/偏好/时序答错：LongMemEval官方裁判: no
- **S3 Rewritten**: `What is the order of the six museums I visited from earliest to latest?`
- **Top Recalled**:
  - [card:551a444e-50c2-4656-8686-966d6a8cc72e] 卡片：551a444e-50c2-4656-8686-966d6a8cc72e 类别：profile 版本：1 对象：user 正文： 用户拥有一辆2018款 Ford Mustang GT，并已改装其排气系统。 引用：message:d_dist_answer_b37…
  - [card:b06ebd85-769e-4e66-971f-6c3370c34b00] 卡片：b06ebd85-769e-4e66-971f-6c3370c34b00 类别：profile 版本：1 对象：user 正文： 用户拥有一台Anker PowerCore 20000移动电源，于购买新手机前一周在Amazon购入，计划在夏威夷旅行中用于给设备充电…
  - [card:ffbe1355-5db1-4697-8614-64f602801c9e] 卡片：ffbe1355-5db1-4697-8614-64f602801c9e 类别：profile 版本：1 对象：user 正文： 用户阅读小说和非虚构作品，近期读完《The Seven Husbands of Evelyn Hugo》《The Silent Pat…
  - [card:e1bf4ab3-5db6-488e-80d5-3ffca6d8f5a1] 卡片：e1bf4ab3-5db6-488e-80d5-3ffca6d8f5a1 类别：profile 版本：1 对象：user 正文： 用户对艺术活动、女性主义艺术及朱迪·芝加哥（Judy Chicago）的作品感兴趣，尤其欣赏《The Dinner Party》。 引…

### `LME-29` (`temporal-reasoning` · 首次消失：`doc_db`)
- **Question**: How many weeks ago did I attend the 'Summer Nights' festival at Universal Studios Hollywood?
- **Gold**: 3 weeks ago
- **Model Answer**: I don’t have any information about you attending a “Summer Nights” festival at Universal Studios Hollywood, so I can’t determine how many weeks ago that was.
- **Judge / Root Cause**: S1提炼遗漏：L0→L1未抽取证据轮次且召回未覆盖L0原文
- **S3 Rewritten**: `How many weeks ago did I attend the 'Summer Nights' festival at Universal Studios Hollywood?`
- **Top Recalled**:
  - [card:551a444e-50c2-4656-8686-966d6a8cc72e] 卡片：551a444e-50c2-4656-8686-966d6a8cc72e 类别：profile 版本：1 对象：user 正文： 用户拥有一辆2018款 Ford Mustang GT，并已改装其排气系统。 引用：message:d_dist_answer_b37…
  - [card:b06ebd85-769e-4e66-971f-6c3370c34b00] 卡片：b06ebd85-769e-4e66-971f-6c3370c34b00 类别：profile 版本：1 对象：user 正文： 用户拥有一台Anker PowerCore 20000移动电源，于购买新手机前一周在Amazon购入，计划在夏威夷旅行中用于给设备充电…
  - [card:ffbe1355-5db1-4697-8614-64f602801c9e] 卡片：ffbe1355-5db1-4697-8614-64f602801c9e 类别：profile 版本：1 对象：user 正文： 用户阅读小说和非虚构作品，近期读完《The Seven Husbands of Evelyn Hugo》《The Silent Pat…

### `LME-31` (`knowledge-update` · 首次消失：`doc_db`)
- **Question**: What was my personal best time in the charity 5K run?
- **Gold**: 25 minutes and 50 seconds (or 25:50)
- **Model Answer**: I don't have that information — there's nothing in our conversation history about a charity 5K run or your personal best time in it. If you'd like, tell me the time and I can note it for future reference.
- **Judge / Root Cause**: S1提炼遗漏：L0→L1未抽取证据轮次且召回未覆盖L0原文
- **S3 Rewritten**: `What was my personal best time in the charity 5K run?`
- **Top Recalled**:
  - [card:551a444e-50c2-4656-8686-966d6a8cc72e] 卡片：551a444e-50c2-4656-8686-966d6a8cc72e 类别：profile 版本：1 对象：user 正文： 用户拥有一辆2018款 Ford Mustang GT，并已改装其排气系统。 引用：message:d_dist_answer_b37…
  - [card:b06ebd85-769e-4e66-971f-6c3370c34b00] 卡片：b06ebd85-769e-4e66-971f-6c3370c34b00 类别：profile 版本：1 对象：user 正文： 用户拥有一台Anker PowerCore 20000移动电源，于购买新手机前一周在Amazon购入，计划在夏威夷旅行中用于给设备充电…
  - [card:ffbe1355-5db1-4697-8614-64f602801c9e] 卡片：ffbe1355-5db1-4697-8614-64f602801c9e 类别：profile 版本：1 对象：user 正文： 用户阅读小说和非虚构作品，近期读完《The Seven Husbands of Evelyn Hugo》《The Silent Pat…
  - [card:860f7e8d-2b9f-4cb3-8025-7111b21c4f2f] 卡片：860f7e8d-2b9f-4cb3-8025-7111b21c4f2f 类别：ongoing_fact 版本：1 对象：user 正文： 用户希望更多学习新技能并拓展不同领域的知识，近期参加了社区中心的“Effective Time Management”工作坊…

### `LME-32` (`knowledge-update` · 首次消失：`doc_db`)
- **Question**: How many titles are currently on my to-watch list?
- **Gold**: 25
- **Model Answer**: I don't have that information — there's nothing in our conversation history about a to-watch list or how many titles are on it.
- **Judge / Root Cause**: S1提炼遗漏：L0→L1未抽取证据轮次且召回未覆盖L0原文
- **S3 Rewritten**: `How many titles are currently on my to-watch list?`
- **Top Recalled**:
  - [card:551a444e-50c2-4656-8686-966d6a8cc72e] 卡片：551a444e-50c2-4656-8686-966d6a8cc72e 类别：profile 版本：1 对象：user 正文： 用户拥有一辆2018款 Ford Mustang GT，并已改装其排气系统。 引用：message:d_dist_answer_b37…
  - [card:b06ebd85-769e-4e66-971f-6c3370c34b00] 卡片：b06ebd85-769e-4e66-971f-6c3370c34b00 类别：profile 版本：1 对象：user 正文： 用户拥有一台Anker PowerCore 20000移动电源，于购买新手机前一周在Amazon购入，计划在夏威夷旅行中用于给设备充电…

### `LME-33` (`knowledge-update` · 首次消失：`doc_db`)
- **Question**: How many new postcards have I added to my collection since I started collecting again?
- **Gold**: 25
- **Model Answer**: I don't have that information. There's nothing in our conversation history about a postcard collection or how many new postcards you've added since restarting it.
- **Judge / Root Cause**: S1提炼遗漏：L0→L1未抽取证据轮次且召回未覆盖L0原文
- **S3 Rewritten**: `How many new postcards have I added to my collection since I started collecting again?`
- **Top Recalled**:
  - [card:551a444e-50c2-4656-8686-966d6a8cc72e] 卡片：551a444e-50c2-4656-8686-966d6a8cc72e 类别：profile 版本：1 对象：user 正文： 用户拥有一辆2018款 Ford Mustang GT，并已改装其排气系统。 引用：message:d_dist_answer_b37…
  - [card:b06ebd85-769e-4e66-971f-6c3370c34b00] 卡片：b06ebd85-769e-4e66-971f-6c3370c34b00 类别：profile 版本：1 对象：user 正文： 用户拥有一台Anker PowerCore 20000移动电源，于购买新手机前一周在Amazon购入，计划在夏威夷旅行中用于给设备充电…
  - [card:e42ae1c1-3a93-4b1d-9f18-4f8d26c40c94] 卡片：e42ae1c1-3a93-4b1d-9f18-4f8d26c40c94 类别：ongoing_fact 版本：1 对象：user 正文： 用户考虑购买一头新奶牛以提高产奶量，候选品种为Brown Swiss或Jersey，尚未做出购买决定。 引用：message…
