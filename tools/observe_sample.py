"""读取一对课程样本并导出图片；不训练、不修改课程数据。"""
from pathlib import Path
import argparse

import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description="观察 NPZ 中的一对源图与目标图")
    parser.add_argument("--split", choices=("train", "val", "test"), default="train")
    parser.add_argument("--index", type=int, default=0, help="样本编号，从 0 开始")
    parser.add_argument("--output", type=Path, help="可选输出目录；默认保存在项目 outputs/observations 下")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]

    # NPZ 类似一个字典：字段名是键，对应的值是 NumPy 数组。
    with np.load(root / "depth_data" / f"{args.split}.npz", allow_pickle=False) as data:
        print("文件中的字段：", data.files)
        sample_ids = data["sample_ids"]
        if not 0 <= args.index < len(sample_ids):
            parser.error(f"--index 应在 0 到 {len(sample_ids) - 1} 之间")

        # 第一个维度是样本编号；取出一张后，RGB 形状由 NCHW 变成 CHW。
        source_images = data["source_images"]
        print("源图数组：", source_images.shape, source_images.dtype)
        source = source_images[args.index]
        target = data["target_images"][args.index]
        depth = data["source_depths"][args.index]
        print("样本标识：", sample_ids[args.index])
        print("源相机内参：\n", data["source_intrinsics"][args.index])
        print("目标相机内参：\n", data["target_intrinsics"][args.index])
        print("源坐标到目标坐标的变换：\n", data["target_from_source"][args.index])

    output = args.output or root / "outputs" / "observations" / f"{args.split}_{args.index:04d}"
    output.mkdir(parents=True, exist_ok=True)

    # Pillow 保存 RGB 图像需要 HWC：(3,120,160) -> (120,160,3)。
    Image.fromarray(source.transpose(1, 2, 0)).save(output / "source.png")
    Image.fromarray(target.transpose(1, 2, 0)).save(output / "target.png")

    # 原始深度为米制数值。这里只映射到灰度供观察，不修改原始深度。
    # 黑到白对应 0 到 5 米，超过 5 米显示白色，缺失值显示黑色。
    valid = np.isfinite(depth) & (depth > 0)
    depth_preview = np.zeros(depth.shape, dtype=np.uint8)
    depth_preview[valid] = np.rint(np.clip(depth[valid] / 5.0, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(depth_preview).save(output / "depth_preview.png")

    print("单张 RGB：", source.shape, "；单张深度：", depth.shape)
    print(f"有效深度占比：{valid.mean():.1%}")
    if valid.any():
        print(f"有效深度范围：{depth[valid].min():.3f} 到 {depth[valid].max():.3f} 米")
    print("图片保存到：", output)


if __name__ == "__main__":
    main()
