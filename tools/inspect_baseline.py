"""导出路线 A 的中间结果。真实深度/目标图仅用于展示，不参与预测。"""
import argparse
import json
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image, ImageDraw
import torch


def rgb_image(chw):
    pixels = np.rint(np.clip(chw.transpose(1, 2, 0), 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(pixels)


def depth_image(depth):
    valid = np.isfinite(depth) & (depth > 0)
    pixels = np.zeros((*depth.shape, 3), dtype=np.uint8)
    gray = np.rint(np.clip(depth[valid] / 5, 0, 1) * 255).astype(np.uint8)
    pixels[valid] = gray[:, None]
    pixels[~valid] = (255, 0, 255)
    return Image.fromarray(pixels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--output", type=Path, help="可选输出目录；默认保存在项目 outputs/baseline 下")
    args = parser.parse_args()
    root = ROOT
    # 线程数由启动环境或课程工具控制，本项目代码不更改 PyTorch 线程设置。
    with np.load(root / "depth_data" / f"{args.split}.npz", allow_pickle=False) as data:
        if not 0 <= args.index < len(data["sample_ids"]):
            parser.error("Sample index out of range.")
        source = data["source_images"][args.index].astype(np.float32) / 255
        target = data["target_images"][args.index].astype(np.float32) / 255
        true_depth = data["source_depths"][args.index]
        cameras = [torch.from_numpy(data[name][args.index:args.index + 1].copy())
                   for name in ("source_intrinsics", "target_intrinsics", "target_from_source")]
        sample_id = str(data["sample_ids"][args.index])
    started = time.perf_counter()
    from model import ViewSynthesizer
    model = ViewSynthesizer()
    model.load_model(root / "model.pt")
    load_seconds = time.perf_counter() - started
    image = torch.from_numpy(source[None])
    started = time.perf_counter()
    with torch.inference_mode():
        stages = model.network.run_stages(image, *cameras)
    predict_seconds = time.perf_counter() - started
    predicted_depth = stages["depth"][0].numpy()
    projected = stages["projected"][0].numpy()
    mask = stages["mask"][0].numpy()
    filled = stages["filled"][0].numpy()

    output = args.output or root / "outputs" / "baseline" / f"{args.split}_{args.index:04d}"
    output.mkdir(parents=True, exist_ok=True)
    pictures = [
        ("1 Source RGB", rgb_image(source)),
        ("2 Predicted depth (0-5m)", depth_image(predicted_depth)),
        ("3 GT depth: display ONLY", depth_image(true_depth)),
        ("4 Target: display ONLY", rgb_image(target)),
        ("5 Geometric projection", rgb_image(projected)),
        ("6 Valid projection mask", Image.fromarray(mask.astype(np.uint8) * 255).convert("RGB")),
        ("7 Simple hole filling", rgb_image(filled)),
        ("8 Absolute RGB error x4", rgb_image(np.abs(filled - target) * 4)),
    ]
    canvas = Image.new("RGB", (4 * 320, 2 * 270), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (title, picture) in enumerate(pictures):
        x, y = (i % 4) * 320, (i // 4) * 270
        draw.text((x + 6, y + 7), title, fill="black")
        canvas.paste(picture.resize((320, 240), Image.Resampling.NEAREST), (x, y + 28))
        picture.save(output / f"stage_{i + 1}.png")
    canvas.save(output / "comparison.png")
    np.save(output / "predicted_depth_metres.npy", predicted_depth, allow_pickle=False)
    mse = float(np.mean((filled.astype(np.float64) - target) ** 2))
    copy_mse = float(np.mean((source.astype(np.float64) - target) ** 2))
    report = {
        "sample_id": sample_id, "python": platform.python_version(), "torch": torch.__version__,
        "cpu": platform.processor(), "threads": torch.get_num_threads(),
        "local_import_and_load_seconds": load_seconds, "local_predict_seconds": predict_seconds,
        "model_bytes": (root / "model.pt").stat().st_size,
        "parameters": sum(p.numel() for p in model.network.parameters()),
        "depth_config": model.network.config,
        "predicted_depth_metres": {"min": float(predicted_depth.min()), "median": float(np.median(predicted_depth)), "max": float(predicted_depth.max())},
        "projection_coverage": float(mask.mean()), "finite_output": bool(np.isfinite(filled).all()),
        "valid_pixels_unchanged_by_fill": bool(np.array_equal(projected[:, mask], filled[:, mask])),
        "single_sample_mse": mse, "single_sample_psnr_db": float(-10 * np.log10(mse)) if mse else None,
        "copy_source_single_sample_psnr_db": float(-10 * np.log10(copy_mse)) if copy_mse else None,
        "note": "One validation sample only, not the official self_check report. No training, calibration or hyperparameter search. GT depth and target do not enter prediction.",
    }
    (output / "diagnostics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("Saved comparison:", output / "comparison.png")


if __name__ == "__main__":
    main()
