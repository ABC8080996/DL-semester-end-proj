"""用课程数据中的真实深度，把源 RGB 几何投影到另一个相机视角。

这是一个诊断实验，不是最终模型：它读取 source_depths，正式预测时不能这样做。
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
# 同时支持 python tools/xxx.py、python -m tools.xxx 和从其他工作目录启动。
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image, ImageDraw

from grading.data_io import load_split


def project_rgb(source_chw, depth_hw, source_k, target_k, target_from_source):
    """反投影源像素、变换三维点、投影到目标图，并用 z-buffer 处理碰撞。"""
    _, height, width = source_chw.shape
    yy, xx = np.indices((height, width), dtype=np.float64)
    pixels = np.stack((xx.ravel(), yy.ravel(), np.ones(height * width)))

    depth = depth_hw.ravel().astype(np.float64)
    valid_depth = np.isfinite(depth) & (depth > 0)

    # K_source^{-1} 把图像像素坐标变成相机射线；乘深度得到源相机坐标点。
    rays = np.linalg.inv(source_k.astype(np.float64)) @ pixels[:, valid_depth]
    points_source = rays * depth[valid_depth][None, :]

    # 课程约定：X_target = target_from_source @ X_source。
    rotation = target_from_source[:3, :3].astype(np.float64)
    translation = target_from_source[:3, 3].astype(np.float64)
    points_target = rotation @ points_source + translation[:, None]
    z_target = points_target[2]

    in_front = np.isfinite(z_target) & (z_target > 1e-6)
    points_target = points_target[:, in_front]
    z_target = z_target[in_front]
    source_indices = np.flatnonzero(valid_depth)[in_front]

    projected = target_k.astype(np.float64) @ points_target
    u = projected[0] / projected[2]
    v = projected[1] / projected[2]
    finite = np.isfinite(u) & np.isfinite(v)
    u, v, z_target, source_indices = u[finite], v[finite], z_target[finite], source_indices[finite]

    # 一个目标像素格子只能放一个颜色。多个点撞到一起时保留离目标相机最近的点。
    pixel_x = np.rint(u).astype(np.int64)
    pixel_y = np.rint(v).astype(np.int64)
    in_bounds = (pixel_x >= 0) & (pixel_x < width) & (pixel_y >= 0) & (pixel_y < height)
    pixel_x, pixel_y = pixel_x[in_bounds], pixel_y[in_bounds]
    z_target, source_indices = z_target[in_bounds], source_indices[in_bounds]
    target_indices = pixel_y * width + pixel_x

    # 先按目标像素分组，再按目标深度从近到远排序；每组第一个就是可见点。
    order = np.lexsort((z_target, target_indices))
    ordered_targets = target_indices[order]
    first_in_pixel = np.r_[True, ordered_targets[1:] != ordered_targets[:-1]]
    winners = order[first_in_pixel]

    output = np.zeros((3, height, width), dtype=np.uint8)
    valid_mask = np.zeros((height, width), dtype=bool)
    flat_output = output.reshape(3, -1)
    flat_output[:, target_indices[winners]] = source_chw.reshape(3, -1)[:, source_indices[winners]]
    valid_mask.ravel()[target_indices[winners]] = True

    stats = {
        "source_depth_pixels": int(valid_depth.sum()),
        "points_in_front_of_target_camera": int(in_front.sum()),
        "projected_inside_target_image": int(in_bounds.sum()),
        "occupied_target_pixels": int(valid_mask.sum()),
        "collision_points_removed_by_z_buffer": int(in_bounds.sum() - valid_mask.sum()),
        "target_coverage_fraction": float(valid_mask.mean()),
    }
    return output, valid_mask, stats


def save_comparison(source, identity, projected, target, output_path):
    """保存源图、恒等投影、目标视角投影和真实目标图的并排对照。"""
    names = ("源图", "恒等投影", "真实位姿投影", "真实目标图")
    images = (source, identity, projected, target)
    width, height = Image.fromarray(source.transpose(1, 2, 0)).size
    header = 28
    canvas = Image.new("RGB", (width * len(images), height + header), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (name, chw) in enumerate(zip(names, images)):
        x = index * width
        draw.text((x + 4, 6), name, fill="black")
        canvas.paste(Image.fromarray(chw.transpose(1, 2, 0)), (x, header))
    canvas.save(output_path)


def main():
    parser = argparse.ArgumentParser(description="真实深度驱动的单样本几何投影诊断")
    parser.add_argument("--split", choices=("train", "val", "test"), default="train")
    parser.add_argument("--index", type=int, default=0, help="样本编号，从 0 开始")
    parser.add_argument("--output", type=Path, help="可选输出目录；默认保存在项目 outputs/geometry_projection 下")
    args = parser.parse_args()

    root = ROOT
    data, manifest = load_split(root / "depth_data", args.split)
    count = len(data["source_images"])
    if not 0 <= args.index < count:
        parser.error(f"--index 应在 0 到 {count - 1} 之间")

    source = data["source_images"][args.index]
    target = data["target_images"][args.index]
    depth = data["source_depths"][args.index]
    source_k = data["source_intrinsics"][args.index]
    target_k = data["target_intrinsics"][args.index]
    pose = data["target_from_source"][args.index]

    # 第一项对照：相机不动，且源、目标相机使用同一内参。
    identity_pose = np.eye(4, dtype=np.float32)
    identity_image, identity_mask, identity_stats = project_rgb(
        source, depth, source_k, source_k, identity_pose
    )
    identity_stats["identity_pixel_mismatches"] = int(
        np.any(identity_image != source, axis=0)[identity_mask].sum()
    )

    # 第二项实验：使用数据记录的真实源相机到目标相机变换与目标内参。
    projected_image, projected_mask, projected_stats = project_rgb(
        source, depth, source_k, target_k, pose
    )

    output_dir = args.output or root / "outputs" / "geometry_projection" / f"{args.split}_{args.index:04d}"
    output_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(source.transpose(1, 2, 0)).save(output_dir / "source.png")
    Image.fromarray(target.transpose(1, 2, 0)).save(output_dir / "target.png")
    Image.fromarray(identity_image.transpose(1, 2, 0)).save(output_dir / "projected_identity.png")
    Image.fromarray(identity_mask.astype(np.uint8) * 255).save(output_dir / "mask_identity.png")
    Image.fromarray(projected_image.transpose(1, 2, 0)).save(output_dir / "projected_pose.png")
    Image.fromarray(projected_mask.astype(np.uint8) * 255).save(output_dir / "mask_pose.png")
    save_comparison(source, identity_image, projected_image, target, output_dir / "comparison.png")

    report = {
        "split": args.split,
        "index": args.index,
        "sample_id": str(data["sample_ids"][args.index]),
        "depth_unit": manifest["depth_unit"],
        "target_from_source_translation_metres": pose[:3, 3].astype(float).tolist(),
        "identity_projection": identity_stats,
        "recorded_pose_projection": projected_stats,
        "note": "真实深度只用于几何诊断；不是最终预测接口的输入。黑色像素需结合对应 mask 判断是否为空洞。",
    }
    (output_dir / "stats.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print("样本：", report["sample_id"])
    print("源到目标平移（米）：", report["target_from_source_translation_metres"])
    print("恒等投影：", json.dumps(identity_stats, ensure_ascii=False))
    print("真实位姿投影：", json.dumps(projected_stats, ensure_ascii=False))
    print("对照图与统计：", output_dir)


if __name__ == "__main__":
    main()
