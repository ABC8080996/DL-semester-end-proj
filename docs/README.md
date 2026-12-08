# 文档入口

先读根目录 PROJECT_MAP.md，了解课程文件、自建工具、预测依赖、数据和运行结果的区别。

| 文档 | 用途 | 性质 |
|---|---|---|
| BASELINE.md | A0模型流程、运行命令和学习观察点 | 当前使用说明，命令随目录更新 |
| BASELINE_PROTOCOL.md | 冻结哪些条件，指标如何计算与解释 | A0评估协议 |
| EXPERIMENT_LOG.md | 实际做过的实验、决策、耗时与结论 | 历史结果，命令使用当前入口 |
| LEARNED_FILL_DISCUSSION.md | A1输入输出、损失和小网络的候选设计 | 讨论稿，不能当成已完成实验 |
| baselines/A0/README.md | 固定指标、图像、动画的索引 | 已冻结证据；不按新结果覆盖 |
| DIRECTORY_REORGANIZATION.md | 2026-12-08目录整理范围和验证结果 | 工程维护记录，不是失败尝试 |
| ../stages/a1/README.md | A1具体模型规格、阅读路径、训练和导出命令 | 已实现，仅小规模核验，未完整训练 |
| experiments/A1/implementation_checks.json | A1代码和两步更新核验摘要 | 程序核验，不是质量评测或失败尝试 |

报告写作优先取实际实验记录和冻结证据；不要把未来方案写成已完成工作。
后续阶段的确定性结果可保存到baselines/A1等独立目录，原始大文件保存在outputs对应目录。
本次目录整理没有移动或修改现有A0证据。
