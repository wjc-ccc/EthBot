# EthBot 记忆系统四基准总览报告 — `v1_baseline` (`mode=memory`)

| 数据集 | 样本数 | S1 L1覆盖 | S7 Recall@N | S8 入上下文 | 压缩率 (均字数) | 端到端 QA | TencentDB 参考标杆 | 对比结论 | 主要消失阶段 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | --- |
| `PersonaMem-v1 (32k Official)` | 49 | 100.0% | 100.0% | 100.0% | 98.9% (1288c) | **42.9%** | 76.10% | 低于 (-33.2pt) | llm_context(28) |
| `LoCoMo-10 (Official Subset, 5 Categories)` | 50 | 15.0% | 10.0% | 10.0% | 97.3% (2191c) | **26.0%** | 78.05% | 低于 (-52.0pt) | doc_db(33), filter(2), llm_context(2) |
| `LongMemEval (ICLR 2025 Official Subset, 6 Abilities + Abstention)` | 36 | 28.1% | 25.0% | 25.0% | 99.3% (2090c) | **27.8%** | 80.00% | 低于 (-52.2pt) | doc_db(22), llm_context(3), dual_recall(1) |
