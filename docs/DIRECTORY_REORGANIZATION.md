# 目录整理记录

日期：2026-12-08。目标是把课程文件、正式预测代码、自建实验工具、文档和本地运行产物区分开，
让新对话能快速确认文件来源和阶段。此为工程维护，不是模型实验，不计入失败尝试。

## 已完成的移动与路径更新

| 原位置 | 新位置 | 用途 |
|---|---|---|
| `_observe_sample.py` | `tools/observe_sample.py` | 查看 NPZ 样本 |
| `_geometric_projection.py` | `tools/geometric_projection.py` | 使用真实深度做教学投影实验 |
| `_inspect_baseline.py` | `tools/inspect_baseline.py` | 查看 A0 中间产物 |
| `prepare_model.py` | `tools/prepare_model.py` | 准备官方源码和权重、打包 checkpoint |
| `evaluate_baseline.py` | `tools/evaluate_baseline.py` | 冻结并评估 A0 验证基线 |

新增根目录 `PROJECT_MAP.md` 作为目录导航和跨对话说明，新增本文件作为整理记录，
新增 `docs/README.md` 作为文档索引。旧文件名历史对应表收录于 PROJECT_MAP。

移动后的脚本根据 `__file__` 定位项目根目录。需要导入根目录课程模块的脚本将项目根加入 `sys.path`，
因此既能从项目根直接运行，也能用 `python -m tools.xxx`；观察工具还接受可选 `--output`。
权重准备脚本移动后仍把 `model.pt` 写到项目根，并从 `outputs/pretrained/` 寻找原始权重。
A0 评估脚本移动后仍把验证数据从 `depth_data/` 读取，输出目录由 `--output` 决定。

课程提供文件保持原位置；`model.py`、`baseline_geometry.py`、third_party、model.pt、A0证据、
数据目录和本地虚拟环境没有移动。A0 Git 标签没有改写。整理未实现 A1。

## 验证

- `python -m unittest discover -s tests -v` 的 6 项几何与接口测试通过，接口检查使用真实本地权重。
- 五个工具的帮助入口（直接脚本和 `python -m tools.<name>`）通过。
- `observe_sample`、`geometric_projection`、`inspect_baseline` 从非项目工作目录完成单样本检查，产物指向独立 `outputs/maintenance/` 子目录。
- 权重准备工具在 `torch.load` 前被拦截，确认移动后仍从根目录 `outputs/pretrained/` 定位源权重；没有下载、重写权重或访问网络。
- 使用冻结的 `outputs/baselines/A0/runtime` 调用未修改的 `make_demo.py`，生成四帧 smoke-test 动画。
- 移动后的 `tools/evaluate_baseline.py` 从根目录完整重算验证集96对，输出至 `outputs/maintenance/A0_after_tools_move/`，未覆盖冻结A0证据。
- 新评估与冻结证据一致：A0 PSNR 15.1872201961 dB、SSIM 0.626516383616、MSE 0.0302885149537、MAE 0.0959490589536；预测包SHA256也相同。
- 评估平均模型阶段耗时约0.3703秒/目标图（本机Windows CPU）；只用于确认脚本运行，不能当作教师统一环境数据。
- 整理前后 `model.pt` SHA256 保持 `0e5e40798663355387925bc5dba956b0e12bf84fcc0617d9afb0495576ce6467`。

独立 smoke-test 文件与日志位于 `outputs/maintenance/directory_reorganization_20261208/`，
完整移动后评估位于 `outputs/maintenance/A0_after_tools_move/`；二者不进Git。
实际 A0 模型阶段指标与冻结的 `docs/baselines/A0/` 不因本次整理而改变。

## 后续约定

`tools/` 是实验/维护工具；正式推理只依赖根目录 `model.py`、`baseline_geometry.py`、`model.pt` 和 `third_party/`。
新增 A1 网络仍遵循先共同确认输入/输出/损失，再编码训练；不要把 A1 或日志放到 A0 冻结证据目录。
