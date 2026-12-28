# EthBot 记忆系统四基准总览报告 — `baseline_no_memory` (`mode=no_memory`)

| 数据集 | 样本数 | S1 L1覆盖 | S7 Recall@N | S8 入上下文 | 压缩率 (均字数) | 端到端 QA | TencentDB 参考标杆 | 对比结论 | 主要消失阶段 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | --- |
| `PersonaMem-v1 (32k Official)` | 49 | 0.0% | 0.0% | 0.0% | 100.0% (0c) | **59.2%** | 76.10% | 低于 (-16.9pt) | doc_db(20) |
| `LoCoMo-10 (Official Subset, 5 Categories)` | 50 | 0.0% | 0.0% | 0.0% | 100.0% (0c) | **20.0%** | 78.05% | 低于 (-58.1pt) | doc_db(40) |
| `LongMemEval (ICLR 2025 Official Subset, 6 Abilities + Abstention)` | 36 | 0.0% | 0.0% | 0.0% | 100.0% (0c) | **11.1%** | 80.00% | 低于 (-68.9pt) | doc_db(32) |
