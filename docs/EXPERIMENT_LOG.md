# 实验记录

## A0：预训练深度到简单填洞的演示链路（2026-12-07）

用户决定：采用路线 A，本轮优先打通链路用于 2026-12-09 周三课堂展示，补全优化和失败尝试留到后续。
AI 实现选择：官方 Depth Anything V2 Metric Hypersim Small；短边 266；最近像素前向投影 + z-buffer；四邻域扩散填洞。
短边是 CPU 演示起点，没有进行分辨率搜索。没有进行本地训练、微调或尺度校准。

### 环境和复现

- 当前项目 .venv：Python 3.13.5，torch 2.14.1+cpu，NumPy 2.5.4，Pillow 13.0.0。
- Windows 11 / AMD CPU，本机无 CUDA。与最终教师 Intel Linux 环境不同。
- 下载来源和权重校验见 third_party/depth_anything_v2/PROVENANCE.json；所有运行资源已包含在项目中。
- 预测所需文件总量（隔离副本，不含缓存和输入）：99,288,902 字节。
- model.pt SHA256：0e5e40798663355387925bc5dba956b0e12bf84fcc0617d9afb0495576ce6467。

```powershell
.\.venv\Scripts\python.exe .\prepare_model.py --download
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe .\make_demo.py
.\.venv\Scripts\python.exe .\inspect_baseline.py --split val --index 0
```

一线程核验通过启动环境 OMP_NUM_THREADS=1、MKL_NUM_THREADS=1；未在学生代码中更改 PyTorch 线程数。
实际运行后生成的 JSON 是本轮测量原始记录，见 outputs/baseline/verification.json 和 val_0000/diagnostics.json。

### 已验证

- 5 项几何/填洞检查 + 1 项真实权重接口检查通过；测试总计约 9.46 秒（非模型训练耗时）。
- 接口检查覆盖 batch 1/2/8、不同源图、相机平移和目标内参变化、恒等视角、输出范围及线程数保持。
- 原版 make_demo.py 成功生成 24 帧、160x120 GIF（394,541 字节），帧间存在实际变化。
- 将运行文件复制到无 depth_data 的临时目录，阻止网络连接后加载及预测成功。
- 隔离进程单线程加载约 0.383 秒，预测一张验证图约 0.415 秒；不是教师服务器正式测量或全数据平均。
- val 第 0 对样本预测深度范围约 1.195-2.021 米；投影覆盖率 67.10%；填洞未改动投影有效像素。
- 该验证样本 PSNR 约 13.50 dB，复制源图约 8.74 dB。仅为单样本诊断，不能据此宣称测试集性能或泛化提升。

### 图像观察与局限

AI 检查 comparison.png：大范围黑洞被填满，但边界出现明显条纹、颜色拖长；预测深度与真实深度也有误差。
GIF 可解码和帧间变化已验证，连续运动中的主观质量待用户观察。
当前填洞只传播邻域颜色，不推断真实隐藏内容；大视角变化不可靠。
NumPy 几何不可微，本轮不能直接用 RGB loss 反传训练深度网络。

### 尚未完成

用户运行观察与关键代码 review；正式全数据自测；训练/适配实验、至少三项真实无提升尝试、最终报告与录屏。
权重下载准备未连续计总耗时，不补造数值；本轮没有训练耗时。
此记录是 A0 基线，不计为失败尝试。
