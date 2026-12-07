"""路线 A 的非学习模块：前向投影、z-buffer 和简单邻域填洞。"""
import numpy as np


def project_rgb(source, depth, source_k, target_k, target_from_source):
    """输入 CHW 浮点 RGB 和 HW 米制 Z 深度；输出 RGB、有效 mask 和投影深度。"""
    _, height, width = source.shape
    yy, xx = np.indices((height, width), dtype=np.float64)
    pixels = np.stack((xx.ravel(), yy.ravel(), np.ones(height * width)))
    z = np.asarray(depth, dtype=np.float64).ravel()
    good = np.isfinite(z) & (z > 0)
    source_indices = np.flatnonzero(good)

    # 核心 1：像素 -> 射线 -> 源相机三维点（深度是 Z，不是射线长度）。
    points_source = (np.linalg.inv(source_k.astype(np.float64)) @ pixels[:, good]) * z[good]
    pose = target_from_source.astype(np.float64)
    points_target = pose[:3, :3] @ points_source + pose[:3, 3:4]
    in_front = np.isfinite(points_target).all(axis=0) & (points_target[2] > 1e-6)
    source_indices = source_indices[in_front]
    points_target = points_target[:, in_front]

    # 核心 2：目标相机三维点 -> 连续像素坐标 -> 最近像素格。
    projected = target_k.astype(np.float64) @ points_target
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = projected[:2] / projected[2:3]
    # 先去除极端坐标，避免浮点转整数溢出；最终范围以取整后坐标为准。
    finite = np.isfinite(uv).all(axis=0) & (np.abs(uv) < 1e9).all(axis=0)
    uv = np.rint(uv[:, finite]).astype(np.int64)
    source_indices = source_indices[finite]
    target_z = points_target[2, finite]
    in_bounds = (uv[0] >= 0) & (uv[0] < width) & (uv[1] >= 0) & (uv[1] < height)
    destinations = uv[1, in_bounds] * width + uv[0, in_bounds]
    source_indices = source_indices[in_bounds]
    target_z = target_z[in_bounds]

    output = np.zeros((3, height, width), dtype=np.float32)
    mask = np.zeros((height, width), dtype=bool)
    projected_depth = np.zeros((height, width), dtype=np.float32)
    if destinations.size:
        # 核心 3：同一像素按深度升序，每组只取最近点，确定已知点之间的可见性。
        order = np.lexsort((target_z, destinations))
        sorted_destinations = destinations[order]
        first = np.r_[True, sorted_destinations[1:] != sorted_destinations[:-1]]
        winners = order[first]
        chosen = destinations[winners]
        output.reshape(3, -1)[:, chosen] = source.reshape(3, -1)[:, source_indices[winners]]
        mask.ravel()[chosen] = True
        projected_depth.ravel()[chosen] = target_z[winners]
    return output, mask, projected_depth


def fill_holes(projected, mask, fallback):
    """四邻域均值从有效边缘逐圈向空洞传播；原有有效像素保持不变。

    这不是生成式补全，不知道被挡住的真实内容；可能出现拉伸、混色和闪烁。
    若没有任何投影点，返回源图 fallback，保证极端输入时输出仍有限。
    """
    filled = projected.copy()
    known = mask.copy()
    if not known.any():
        return fallback.copy()
    height, width = known.shape
    for _ in range(height + width):
        if known.all():
            break
        colors = np.zeros_like(filled)
        counts = np.zeros_like(known, dtype=np.float32)
        # 每轮只使用上一轮已有颜色，避免扫描方向影响结果。
        colors[:, 1:] += filled[:, :-1] * known[None, :-1]
        counts[1:] += known[:-1]
        colors[:, :-1] += filled[:, 1:] * known[None, 1:]
        counts[:-1] += known[1:]
        colors[:, :, 1:] += filled[:, :, :-1] * known[None, :, :-1]
        counts[:, 1:] += known[:, :-1]
        colors[:, :, :-1] += filled[:, :, 1:] * known[None, :, 1:]
        counts[:, :-1] += known[:, 1:]
        new = ~known & (counts > 0)
        filled[:, new] = colors[:, new] / counts[new]
        known[new] = True
    return filled
