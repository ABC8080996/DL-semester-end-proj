# A1：只改变空洞补全的小网络

状态（2026-12-08）：代码、训练和导出链路已实现；完成训练/验证各2对、2次参数更新的冒烟核验。
尚未完整训练或评测，不能宣称比A0更好；根目录model.py和model.pt继续是A0。

## 本阶段文件

| 文件 | 用途 |
|---|---|
| network.py | 5通道输入、118915参数小U-Net、mask合成规则 |
| objective.py | 空洞RGB MSE，含无空洞时的安全处理 |
| pipeline.py / model.py | 冻结深度/投影，补全网络和课程接口 |
| a0_backbone.py | 从outputs/baselines/A0/runtime/model.py原样复制的冻结前端；来源是本项目A0，不是另一份新方法 |
| cache.py | 生成训练/验证投影缓存，并提供Dataset |
| train.py | CPU训练、验证、best/last checkpoint和日志 |
| export.py | 将深度和补全参数组装为独立、离线可运行的目录 |
| common.py | 路径、默认配置、SHA256与前端一致性核对 |
| tests/test_learning.py | 分母、梯度、合成、形状、无空洞不更新等检查 |

A0投影调用共同的baseline_geometry.py，不改投影规则；冻结的第三方深度实现仍由third_party提供。
代码在stages/a1，大型运行文件在outputs/A1，核验摘要在docs/experiments/A1，不与A0结果混放。

## 先读三处

1. network.py中的SmallHoleUNet.forward：5通道输入如何经过编码、下采样、跳跃连接和解码得到I_network。
2. objective.py中的hole_mse：expand_as将空洞mask扩成3通道，分母已含RGB三份，所以不再额外乘3。
3. train.py中的one_update：zero_grad -> network -> loss -> backward -> optimizer.step；整批无空洞时跳过更新。

I_network是网络直接输出的候选RGB；compose_rgb之后才是I_out。
空洞MSE按全部空洞颜色值归一化，不是用3缩小一个原本已平均的误差。
固定有效像素意味着：若改为对I_out计算整图MSE，有效区域的固定误差也不会对补全网络产生梯度。

## 已锁定的初版规格

- 输入：[B,5,H,W]，依次为目标投影RGB(3)、有效mask(1)、目标投影Z深度/20米(1)。
- 空洞的RGB和深度输入为0；黑色物体通过mask与空洞区分；真实目标图只用于标签。
- 输出：[B,3,H,W]，Sigmoid限制[0,1]，表示I_network。
- 通道16/32/64，两次2倍下采样和上采样；跳跃连接保留细节。
- Conv3x3+GroupNorm(4组)+ReLU；GroupNorm不依赖batch统计，适合小批次。
- I_out=where(mask,投影RGB,I_network)，有效像素逐值不变。
- 仅训练补全模块；A0米制深度、预处理、相机投影和z-buffer全部冻结。
- 第一轮：空洞MSE，Adam，学习率0.001，batch=8，seed=0，CPU，10 epochs。
- 不加数据增强、GAN或多种损失。最佳checkpoint按验证集空洞MSE选择，尚不自动替换A0。

## 你接下来运行的完整实验（项目根目录PowerShell）

环境变量只影响本次Shell启动的进程；模型代码不修改PyTorch线程数。

```powershell
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:PYTHONIOENCODING = "utf-8"

# 1. 完整缓存train368对、val96对；每份源图只需计算一次深度。
.\.venv\Scripts\python.exe -m stages.a1.cache

# 2. 第一轮完整训练。不要加--smoke-test。
.\.venv\Scripts\python.exe -m stages.a1.train --output outputs/A1/runs/first --epochs 10
```

cache准备的是源RGB和相机得到的前端结果，不读取source_depths。
缓存中有target_rgb标签，但build_features从不接收它。
正式训练拒绝不完整的368/96缓存，避免把两对样本核验误当成训练。
缓存和run目录存在时拒绝覆盖；再次实验用独立命名，不修改A0。
history.csv逐epoch记录训练空洞MSE、验证空洞MSE/MAE、整图MSE/PSNR和真实耗时。
train.log/config.json记录设备、配置、源码/数据/权重哈希；best.pt和last.pt仅存本阶段训练权重等信息。
epoch计时包括训练和验证；训练并不调用大型深度网络，已经使用缓存。

## 训练完成后才导出候选模型

```powershell
.\.venv\Scripts\python.exe -m stages.a1.export --checkpoint outputs/A1/runs/first/best.pt --output outputs/A1/runs/first/runtime
.\.venv\Scripts\python.exe .\make_demo.py --submission outputs/A1/runs/first/runtime --output outputs/A1/runs/first/demo
```

导出目录包含独立model.py/model.pt、所需stages/a1运行代码、共同几何和第三方深度代码/许可。
预测不联网，不需要缓存、训练集、真实目标或真实深度。参数全注册在self.network。
是否保留A1，要继续比较同一验证集的课程主指标、空洞误差、A0固定图和相同轨迹GIF。
当前脚本每epoch的验证指标用于训练监控，不是课程正式评测报告；SSIM和固定对照在完整训练后的比较阶段计算。

## 本轮已做的核验，不能作为质量结论

- 5项语义检查通过，尤其验证非空洞预测的loss梯度为0。
- outputs/A1/smoke/cache只含train/val各2对，验证投影mask和A0输出逐值相同。
- outputs/A1/smoke/run运行2个epoch、总计2次Adam更新；参数确实变化。
- 用--allow-smoke显式导出至outputs/A1/smoke/runtime，原版make_demo成功生成4帧。
- 导出模型通过batch1/2/8、恒等视角、相机变化、有效颜色不变和断网推理核验。
- 同一线程配置下，缓存与现场计算的投影、mask、目标深度逐值相同。
- 未完整训练、未跑完整A1验证/公开测试、未认定提升、未登记失败尝试。

小样本loss下降只证明链路可学习，不证明泛化；冒烟权重默认禁止作为正式候选导出。
