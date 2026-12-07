# A0 基线证据索引

验证日期：2026-12-07。协议和固定样本在本次测量前确定。

- report.md：简洁结果表。
- summary.json：完整数据集/模型配置、指标、区域诊断、耗时和环境。
- protocol.json：固定代码、权重、指标实现、数据清单、演示文件的 SHA256。
- per_sample.csv：96 对验证图的逐样本诊断；主报告仍使用全数据统一累加指标。
- run.log：实际运行输出。
- panels/val_0000、0024、0048、0072、0095.png：运行前固定编号的对照图。
- demo/：固定验证源图0、24帧和默认0.05米轨迹的 GIF、源图、相机参数。

原始预测和 mask：outputs/baselines/A0/predictions_and_masks.npz。
可直接加载的本地运行快照：outputs/baselines/A0/runtime/。
上述大型本地资源不在 Git 内，不能仅凭 checkout 恢复权重；需要保留/备份或按 prepare_model.py 重建。
Git 内记录的权重哈希可以校验恢复出的文件是否与基线一致。

从冻结快照重现动画：

```powershell
.\.venv\Scripts\python.exe .\make_demo.py --submission outputs/baselines/A0/runtime --output outputs/demo_A0_recheck
```

结论边界：本次A0在96对验证集的主指标优于复制源图和空洞置黑投影，不代表隐藏测试集结论。
空洞占25.21%的目标像素，贡献约65.07%的总平方误差；这支持只改填洞的研究方向，不能保证小网络一定有效。
固定图中可见大孔洞条纹/拉伸；有效区域也仍有错位。只改空洞不能消除全部误差。
mask是投影覆盖指示，不是真实遮挡或正确性标签。

这是比较锚点，不计作失败尝试。本轮未实现或训练小型补全模型。
