# 项目目录导航与跨对话交接

更新日期：2026-12-08。本文件是目录入口，适合新对话先阅读；作业要求仍以课程 README.md 为准。
当前已实现并冻结 A0：预训练米制深度 -> 几何投影 -> 四邻域扩散填洞。
A1（只改变空洞修补的小模型）代码与训练/导出链路已实现；仅完成2对样本、2次更新的冒烟核验，未完整训练。
根目录模型仍为A0。A1独立位于stages/a1/，运行产物在outputs/A1/。

## 1. 先从哪里看

| 要做什么 | 入口 |
|---|---|
| 查作业、接口、报告和提交要求 | README.md（课程原文） |
| 理解当前推理 | model.py -> baseline_geometry.py；网络定义在 third_party/ |
| 运行课堂动画 | make_demo.py（课程工具） |
| 看深度/投影/填洞各阶段 | tools/inspect_baseline.py |
| 看已完成实验和关键数值 | docs/EXPERIMENT_LOG.md、docs/baselines/A0/report.md |
| 找固定图片、GIF和A0恢复方法 | docs/baselines/A0/README.md |
| 理解补全设计推理 | docs/LEARNED_FILL_DISCUSSION.md（当前实现见stages/a1/） |
| 阅读和运行A1 | stages/a1/README.md -> network.py、objective.py、train.py |
| 找其余文档 | docs/README.md |

## 2. 实际目录与来源

```text
world_model/
├── PROJECT_MAP.md                 本项目目录导航（本文件）
├── README.md                      [课程] 作业要求，不用项目说明覆盖它
├── requirements.txt               [课程] 统一依赖
├── members.example.json           [课程] 成员信息格式示例，不是最终 members.json
├── download_data.py               [课程] 下载数据
├── data_tools.py                  [课程] 整理原始数据
├── self_check.py                  [课程] 最终模型公开测试集自测入口
├── make_demo.py                   [课程] 调用模型生成视差动画
├── grading/                       [课程] 数据检查、指标和评测，不修改
│
├── model.py                       [本项目] 课程接口实现、深度预处理与三阶段调用
├── baseline_geometry.py           [本项目] A0投影与扩散填洞，当前运行依赖
├── model.pt                       [本地权重] 当前代码匹配的参数与配置，不进Git
├── third_party/                   [外部资源] Depth Anything V2适配源码
│   └── depth_anything_v2/          包含LICENSE、PROVENANCE.json、模型卡及网络代码
│
├── tools/                         [本项目] 学习实验/观察/准备/评估脚本
│   ├── __init__.py                允许使用 python -m tools.xxx
│   ├── observe_sample.py          数据观察：抽一对NPZ样本导出图片
│   ├── geometric_projection.py    原理实验：真实深度驱动投影，不是正式模型
│   ├── inspect_baseline.py        A0中间结果观察，不是正式质量评测
│   ├── prepare_model.py           下载官方资源并包装权重，不是训练
│   └── evaluate_baseline.py       A0验证集冻结和评估，不是课程self_check
├── tests/                         [本项目] 程序行为检查，不是数据集test划分
│   ├── test_geometry.py           恒等、位移、遮挡竞争、填洞等语义检查
│   └── test_model_interface.py    真实权重接口、批次与相机控制检查
├── stages/a1/                    [A1阶段] 小型补全网络、loss、缓存、训练、导出及独立检查
│   ├── network.py、objective.py   核心网络与空洞MSE
│   ├── pipeline.py、model.py      A1预测接口，根目录A0不替换
│   ├── a0_backbone.py            冻结A0前端的源码副本，保持前端对照条件
│   └── cache.py、train.py、export.py  A1专属命令，见本目录README
├── docs/                          [本项目] 学习说明、协议、讨论稿、实验记录
│   └── baselines/A0/              已冻结并进入Git的小型结果证据
│
├── depth_data/                    [本地数据] manifest.json、train/val/test.npz
├── raw_tum/                       [本地数据] 原始TUM数据
├── outputs/                       [本地产物] 默认不进Git，含重要运行快照
│   ├── observations/              NPZ样本观察图
│   ├── geometry_projection/       真实深度投影实验结果
│   ├── baseline/                  单样本A0中间结果（旧名字保留）
│   ├── baselines/A0/              A0整体验证集结果
│   │   ├── runtime/               A0代码+匹配权重+第三方源码，可离线运行
│   │   ├── predictions_and_masks.npz  A0全部验证预测与mask
│   │   ├── protocol.json、summary.json、per_sample.csv、run.log
│   │   ├── panels/                固定编号对照图
│   │   └── demo/                  A0固定源图、GIF和轨迹
│   ├── demo/                      make_demo默认输出，可被再次运行覆盖
│   ├── pretrained/                官方原始下载权重
│   ├── maintenance/               工程整理的临时验证结果，不作为模型实验结论
│   └── A1/                       A1专属缓存、训练与导出；smoke/仅程序核验，不是有效训练结果
├── .venv/                         本地Python环境，不进Git、不提交
├── .git/                          本地Git历史
├── .gitignore、.gitattributes      Git忽略和文本/二进制约定
└── exercise_3/                    整理时为空的遗留目录，无代码依赖；原样保留
```

“课程提供”描述代码来源，不意味着必须把这些文件全部交上去。
model.py 原来由课程提供接口骨架，当前实现由本项目完成；third_party 不是自主网络实现。
tools/geometric_projection.py保留早期教学实验，正式模型使用baseline_geometry.py，二者不应误混用。

## 3. 当前常用命令

以下命令在项目根目录 PowerShell 运行，直接使用 .venv，无须先激活环境。

```powershell
# 当前模型动画；结果写到 outputs/demo
.\.venv\Scripts\python.exe .\make_demo.py

# 观察预训练深度、原始投影、mask及填洞
.\.venv\Scripts\python.exe .\tools\inspect_baseline.py --split val --index 0

# 早期学习实验
.\.venv\Scripts\python.exe .\tools\observe_sample.py --split train --index 0
.\.venv\Scripts\python.exe .\tools\geometric_projection.py --split train --index 0

# 程序检查，不是质量评测
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# 不切换工作区，使用冻结A0快照重新生成动画
.\.venv\Scripts\python.exe .\make_demo.py --submission outputs/baselines/A0/runtime --output outputs/demo_A0_recheck
```

三个观察脚本支持 --output 自选目录，省略时输出位置与整理前相同。
脚本内部从 __file__ 定位项目根目录；也可在根目录用 -m tools.inspect_baseline 等形式启动。
用户给定的相对 --output 路径按启动时工作目录解析；从其他目录运行时建议给绝对输出路径。

仅在确需重新准备A0权重时运行：

```powershell
.\.venv\Scripts\python.exe .\tools\prepare_model.py --download
```

prepare_model会写根目录model.pt，带--download还会写third_party；之后开发A1时不要无意覆盖当前权重。
已有官方原始权重时可省略--download离线重新包装。

重新评估A0（现有默认A0目录已存在，会拒绝覆盖）：

```powershell
.\.venv\Scripts\python.exe .\tools\evaluate_baseline.py --output outputs/baselines/A0_repeat_01
```

此脚本仍专门服务A0：运行前应确认根目录模型仍为A0；不能在换成A1后沿用A0标签和报告命名。
最终课程自测命令仍为根目录 self_check.py，但应对独立组装的提交目录运行，避免把开发材料算入模型文件。

## 4. 旧路径迁移表

| 整理前根目录文件 | 当前路径 |
|---|---|
| _observe_sample.py | tools/observe_sample.py |
| _geometric_projection.py | tools/geometric_projection.py |
| _inspect_baseline.py | tools/inspect_baseline.py |
| prepare_model.py | tools/prepare_model.py |
| evaluate_baseline.py | tools/evaluate_baseline.py |

早期聊天中还出现过没有下划线的 observe_sample.py、geometric_projection.py、inspect_baseline.py，
现在统一使用tools/下的名字。旧根目录不保留转发脚本，以免继续造成入口混淆。
docs/EXPERIMENT_LOG.md 的命令已更新为当前入口，历史结果保留原记录。
历史 Git 标签仍使用旧布局，docs/baselines/A0 中的冻结证据按原样保存。

## 5. 阶段与提交边界

| 阶段 | 代码或材料 | 状态 |
|---|---|---|
| 任务和数据理解 | 课程说明、observe_sample | 已进行 |
| 真实深度几何诊断 | geometric_projection | 已进行，不是正式预测 |
| A0可运行系统 | model.py、baseline_geometry.py、third_party、model.pt | 已实现，推理不读真实深度/目标图 |
| A0验证与冻结 | evaluate_baseline、docs/baselines/A0、outputs/baselines/A0 | 已完成，验证集96对 |
| A1学习式空洞补全 | stages/a1/、docs/experiments/A1/ | 网络/训练/导出代码就绪，仅冒烟检查；完整训练待用户运行 |
| 最终交付 | train.py、train.log、report.pdf、正式评测报告、members.json、视频等 | 尚未齐备 |

当前预测必需：model.py、baseline_geometry.py、model.pt、third_party/（含许可和来源）。
课程还要求训练/适配复现代码与报告等，prepare_model不是训练，不能只靠当前运行文件宣称作业完成。
tools、tests、PROJECT_MAP以及整份docs是开发资产；可提炼为报告内容，不代表都要复制入提交文件夹。
以后在submissions/本人学号姓名/单独组装材料，保持相对导入布局；具体内容以README为准。
不要把虚拟环境、数据、原始下载权重、开发历史和全部outputs直接压缩提交。

## 6. Git与冻结A0

- a0-before-learned-fill：A0运行代码的初始标签；a0-baseline-recorded：A0证据记录标签。
- model.pt、depth_data和outputs不由Git恢复。outputs/baselines/A0/runtime是可直接运行的本地快照，需要备份。
- docs/baselines/A0中的小型结果进入Git，适合报告和演示；SHA256用于校验，不能代替权重文件。
- 本次只整理工具入口和活文档，model.py仅更新报错里的准备脚本路径；不切换分支、不重写A0标签、不改冻结证据，不改变模型/几何行为。
- 新对话要继续A1前，应先读取本文件及git status，再确认共享工作区有没有其他对话正在修改。
- 所有阶段共享同一工作目录；在一处切分支会影响其他对话。展示A0优先用运行快照。

本次整理检查记录：docs/DIRECTORY_REORGANIZATION.md。
