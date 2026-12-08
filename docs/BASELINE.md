# 路线 A：课堂演示基线

## 本轮边界

实现：官方预训练米制深度 -> 几何投影（最近像素 + z-buffer）-> 四邻域均值扩散填洞。
没有本地训练、微调、尺度标定、测试集调参或学习式补全；不把填洞说成恢复真实背景。
模型仅接收源 RGB、源/目标内参及相对位姿。真实目标图和真实深度只在独立观察脚本里展示。

## 运行（在 D:\world_model 下）

已准备 model.pt 时不需要再次下载；下面命令均使用当前 .venv。

```powershell
.\.venv\Scripts\python.exe .\make_demo.py
.\.venv\Scripts\python.exe .\tools\inspect_baseline.py --split val --index 0
```

默认动画：outputs/demo/demo.gif；同行保存 source.png 和 demo_camera.json。
中间结果：outputs/baseline/val_0000/comparison.png 和 diagnostics.json。
如需一线程计时，在独立 PowerShell 会话设置 OMP_NUM_THREADS=1 和 MKL_NUM_THREADS=1 后运行观察脚本。
课程 make_demo 自行设置一线程；学生 model.py 不更改线程数。

重新准备模型（只有此步骤联网）：

```powershell
.\.venv\Scripts\python.exe .\tools\prepare_model.py --download
```

已有原始权重 outputs/pretrained/*.pth 时可去掉 --download，仅重新包装 checkpoint。
短边 266 是为本次 CPU 演示设置的起点，不是通过搜索得到的最佳配置。
原始官方默认短边 518；本项目用 torch bicubic/双线性插值替代 OpenCV 预处理。
所有相机几何仍在原始 160x120 的坐标下运算，网络深度缩放回 120x160 后才投影。

## 重要代码（先读这三处）

1. model.py 的 estimate_depth：NCHW [0,1] RGB -> 调整尺寸/归一化 -> 预训练网络 -> NHW 米制 Z 深度。
2. baseline_geometry.py 的 project_rgb：与之前真实深度实验的几何相同，但改为浮点 RGB，能处理无可见点。
3. baseline_geometry.py 的 fill_holes：mask 为真的颜色不变，空洞每轮取已知四邻域的均值。

load_model：从本地 model.pt 恢复配置和参数；网络注册在 self.network.depth_model。
predict：只做推理；eval 冻结模型状态，inference_mode 关闭梯度记录。本轮没有 loss/backward/optimizer。
同一批重复源图共享深度计算，随后仍为每组相机独立投影；不同调用之间不缓存源图。
几何与填洞在 NumPy 中执行，不可微；未来若用 RGB 损失联合训练深度，需要另外设计。

## 本轮学习任务和停止条件

运行 make_demo 和 tools/inspect_baseline.py 后，观察：

- 对照预测深度和真实深度，远近关系是否一致？灰度统一 0-5 米，越亮越远，缺失值为紫色。
- 对照投影、mask、填洞结果：黑洞消失的位置是否出现颜色拉长或前后景混合？
- 对照源图和 GIF：近处物体和远处背景的相对移动是否不同？边缘是否闪烁？
- 用一句话解释 source_depths 为何不再是 predict 的输入；补全为何不能保证是真实内容。

验收：接口输出有效，离线可运行，make_demo 生成轨迹和 GIF，并能解释三个模块。
不要求本轮胜过复制源图或完成最终报告；单样本诊断数字不是正式评测报告。

## 外部资源与自主适配

网络：Depth Anything V2 Small / metric Hypersim，官方预训练权重，约 24.8M 参数。
官方代码和权重的固定版本、SHA256、许可及更改记录见 third_party/depth_anything_v2/PROVENANCE.json。
许可全文和模型卡同目录保留。没有安装新第三方依赖。
本项目适配：去除依赖 OpenCV 的图像辅助方法、torch 预处理、CPU 批次控制、课程接口、几何渲染、填洞和可视化。

论文：Yang et al., Depth Anything V2, NeurIPS 2024, arXiv:2406.09414。
方法背景：Shih et al., 3D Photography using Context-aware Layered Depth Inpainting, CVPR 2020。
注意：本项目仅借鉴几何+补全的模块思想，不是 3D Photo Inpainting 的 LDI 方法复现。

## 提交前需保留的运行文件

model.py、model.pt、baseline_geometry.py、third_party/（含许可及来源）。
tools/prepare_model.py 是重现权重准备/适配的脚本，不是训练代码。
最终课程所需 train.py、train.log、报告、评测报告和录屏等仍须在后续补齐，不能将当前版本称为完整作业交付。
不要直接用整个工作目录做 submission：raw_tum、虚拟环境及下载的原始权重不是预测所需文件。
