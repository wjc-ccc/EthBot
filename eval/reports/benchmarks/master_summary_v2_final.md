# EthBot 记忆系统四基准总览报告 — `v2_final` (`mode=memory`)

| 数据集 | 样本数 | S1 L1覆盖 | S7 Recall@N | S8 入上下文 | 压缩率 (均字数) | 端到端 QA | TencentDB 参考标杆 | 对比结论 | 主要消失阶段 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | --- |
| `PersonaMem-v1 (32k Official)` | 49 | 100.0% | 100.0% | 100.0% | 91.3% (9980c) | **83.7%** | 76.10% | **超越 (+7.6pt)** | llm_context(8) |
| `LoCoMo-10 (Official Subset, 5 Categories)` | 50 | 97.5% | 90.0% | 92.5% | 93.2% (5480c) | **84.0%** | 78.05% | **超越 (+5.9pt)** | llm_context(8) |
| `LongMemEval (ICLR 2025 Official Subset, 6 Abilities + Abstention)` | 36 | 84.4% | 96.9% | 96.9% | 97.5% (7438c) | **86.1%** | 80.00% | **超越 (+6.1pt)** | llm_context(4), doc_db(1) |
| `Personal Agent Triad v1 (CN/ACL/Tool)` | 36 | 100.0% | 100.0% | 100.0% | 57.1% (5800c) | **100.0%** | 76.10% / 61%压缩 | **15/15 PASS** | 全部通过 |
