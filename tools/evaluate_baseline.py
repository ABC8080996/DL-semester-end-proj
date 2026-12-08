"""固定 A0 运行快照，使用课程指标评测验证集；不改模型、不训练、不读取测试集。"""
import argparse
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FIXED_INDICES = (0, 24, 48, 72, 95)
RUNTIME_FILES = ("model.py", "baseline_geometry.py", "model.pt")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def freeze_run(output):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite baseline evidence: {output}")
    # 比较的是冻结的运行代码；无需要求整个项目工作树都没有无关编辑。
    dirty = git("status", "--porcelain", "--", "model.py", "baseline_geometry.py", "third_party")
    if dirty:
        raise RuntimeError("Commit runtime changes before freezing a baseline:\n" + dirty)
    output.mkdir(parents=True)
    runtime = output / "runtime"
    runtime.mkdir()
    for name in RUNTIME_FILES:
        shutil.copy2(ROOT / name, runtime / name)
    shutil.copytree(ROOT / "third_party", runtime / "third_party", ignore=shutil.ignore_patterns("__pycache__"))
    hashes = {p.relative_to(runtime).as_posix(): sha256(p)
              for p in sorted(runtime.rglob("*")) if p.is_file()}
    protocol = {
        "baseline": "A0: frozen metric depth + nearest-pixel projection + four-neighbour mean fill",
        "started_at": datetime.now().astimezone().isoformat(),
        "git_commit": git("rev-parse", "HEAD"),
        "runtime_base_tag": "a0-before-learned-fill",
        "runtime_base_commit": git("rev-parse", "a0-before-learned-fill"),
        "evaluation_script_sha256": sha256(Path(__file__)),
        "split": "val", "batch_size": 8, "requested_threads": 1,
        "fixed_indices": list(FIXED_INDICES),
        "sample_selection": "Fixed indices chosen before this run; not sorted by model quality.",
        "metrics": {
            "full_image": "Unmodified grading.metrics.ImageMetrics: dataset-aggregated PSNR, SSIM, MSE, MAE.",
            "regions": "RGB errors pooled over hole/valid pixels using the SAME frozen projection mask; diagnostics only.",
            "coverage": "Occupied target pixels / all target pixels; never a correctness score.",
            "timing": "Model import/load and run_stages wall time separated from metrics and plotting; local CPU only.",
        },
        "runtime_sha256": hashes,
        "runtime_bytes": sum(p.stat().st_size for p in runtime.rglob("*") if p.is_file()),
        "course_metrics_sha256": sha256(ROOT / "grading" / "metrics.py"),
        "manifest_sha256": sha256(ROOT / "depth_data" / "manifest.json"),
    }
    write_json(output / "protocol.json", protocol)
    return protocol


def pixel_errors(prediction, target, mask=None):
    import numpy as np

    difference = prediction.astype(np.float64) - target.astype(np.float64)
    if mask is not None:
        difference = difference.transpose(0, 2, 3, 1)[mask]
    return {"values": int(difference.size), "squared_sum": float(np.sum(difference ** 2)),
            "absolute_sum": float(np.sum(np.abs(difference)))}


def finish_errors(errors):
    import math

    count = errors["values"]
    if not count:
        return {"rgb_values": 0, "mse": None, "mae": None, "psnr_db": None}
    mse = errors["squared_sum"] / count
    return {"rgb_values": count, "mse": mse, "mae": errors["absolute_sum"] / count,
            "psnr_db": -10 * math.log10(mse) if mse else None}


def save_panel(folder, index, source, target, projected, mask, prediction):
    import numpy as np
    from PIL import Image, ImageDraw

    def rgb(x):
        return Image.fromarray(np.rint(np.clip(x.transpose(1, 2, 0), 0, 1) * 255).astype(np.uint8))

    pictures = [("Source / copy baseline", rgb(source)), ("Ground-truth target", rgb(target)),
                ("Projection before fill", rgb(projected)),
                ("Projection mask: white=covered", Image.fromarray(mask.astype(np.uint8) * 255).convert("RGB")),
                ("A0 simple fill", rgb(prediction)), ("Absolute RGB error x4", rgb(np.abs(prediction - target) * 4))]
    canvas = Image.new("RGB", (960, 540), "white")
    draw = ImageDraw.Draw(canvas)
    for slot, (label, picture) in enumerate(pictures):
        x, y = slot % 3 * 320, slot // 3 * 270
        draw.text((x + 6, y + 7), label, fill="black")
        canvas.paste(picture.resize((320, 240), Image.Resampling.NEAREST), (x, y + 28))
    canvas.save(folder / f"val_{index:04d}.png")


def evaluate_frozen(output):
    import numpy as np
    import torch

    from grading.data_io import load_split
    from grading.metrics import ImageMetrics, validate_rgb_output

    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    runtime = output / "runtime"
    for name, expected in protocol["runtime_sha256"].items():
        if sha256(runtime / name) != expected:
            raise RuntimeError("Frozen runtime changed: " + name)
    if torch.get_num_threads() != protocol["requested_threads"]:
        raise RuntimeError("Start with OMP_NUM_THREADS=1 and MKL_NUM_THREADS=1 for comparable timing.")
    data, manifest = load_split(ROOT / "depth_data", "val")
    source_images = data["source_images"].astype(np.float32) / 255
    targets = data["target_images"].astype(np.float32) / 255
    cameras = [torch.from_numpy(data[name].astype(np.float32))
               for name in ("source_intrinsics", "target_intrinsics", "target_from_source")]
    count = len(source_images)
    if count <= max(FIXED_INDICES):
        raise RuntimeError("Fixed panel indices require the expected 96-pair validation split.")

    sys.path.insert(0, str(runtime))
    started = time.perf_counter()
    from model import ViewSynthesizer
    model = ViewSynthesizer()
    model.load_model(runtime / "model.pt")
    load_seconds = time.perf_counter() - started
    # 避免误用工作目录里后续修改过的模块。
    for name in ("model", "baseline_geometry", "third_party.depth_anything_v2.dpt"):
        imported_path = Path(sys.modules[name].__file__).resolve()
        if not imported_path.is_relative_to(runtime):
            raise RuntimeError(f"Imported non-frozen module {name}: {imported_path}")

    names = ("copy_source", "projection_black_holes", "a0_simple_fill")
    metrics = {name: ImageMetrics() for name in names}
    regions = {name: {region: {"values": 0, "squared_sum": 0., "absolute_sum": 0.}
                      for region in ("holes", "valid_projection")}
               for name in ("copy_source", "a0_simple_fill")}
    predictions = np.empty_like(source_images)
    masks = np.empty((count, *source_images.shape[-2:]), dtype=bool)
    rows, batch_seconds = [], []
    changed_valid_values = 0
    panels = output / "panels"
    panels.mkdir()
    for start in range(0, count, protocol["batch_size"]):
        end = min(start + protocol["batch_size"], count)
        images = torch.from_numpy(source_images[start:end])
        batch_cameras = [item[start:end] for item in cameras]
        started = time.perf_counter()
        with torch.inference_mode():
            stages = model.network.run_stages(images, *batch_cameras)
        batch_seconds.append(time.perf_counter() - started)
        prediction = validate_rgb_output(stages["filled"], tuple(images.shape)).astype(np.float32)
        mask = stages["mask"].numpy()
        projection = stages["projected"].numpy()
        target = targets[start:end]
        predictions[start:end], masks[start:end] = prediction, mask
        methods = {"copy_source": source_images[start:end], "projection_black_holes": projection,
                   "a0_simple_fill": prediction}
        for name, values in methods.items():
            metrics[name].update(values, target)
            if name in regions:
                for region, selected in (("holes", ~mask), ("valid_projection", mask)):
                    errors = pixel_errors(values, target, selected)
                    for key, value in errors.items():
                        regions[name][region][key] += value
        difference_valid = (prediction != projection).transpose(0, 2, 3, 1)[mask]
        changed_valid_values += int(difference_valid.sum())
        for local, index in enumerate(range(start, end)):
            row = {"index": index, "sample_id": str(data["sample_ids"][index]),
                   "projection_coverage": float(mask[local].mean()), "hole_pixels": int((~mask[local]).sum())}
            for name in ("copy_source", "a0_simple_fill"):
                for region, selected in (("full", None), ("holes", ~mask[local:local+1])):
                    values = finish_errors(pixel_errors(methods[name][local:local+1], target[local:local+1], selected))
                    row.update({f"{name}_{region}_{key}": values[key] for key in ("mse", "mae", "psnr_db")})
            rows.append(row)
            if index in FIXED_INDICES:
                save_panel(panels, index, source_images[index], targets[index], projection[local], mask[local], prediction[local])
        print(f"Validation: {end}/{count}; model time {batch_seconds[-1]:.3f}s for {end-start} pairs", flush=True)

    if changed_valid_values:
        raise RuntimeError("A0 fill unexpectedly changed known projection pixels")
    results = {name: accumulator.result() for name, accumulator in metrics.items()}
    regional_results = {name: {region: finish_errors(value) for region, value in partition.items()}
                        for name, partition in regions.items()}
    for name in regions:
        full = results[name]["mse"]
        pieces = regions[name]
        reconstructed = sum(value["squared_sum"] for value in pieces.values()) / sum(value["values"] for value in pieces.values())
        if not np.isclose(full, reconstructed, rtol=1e-12, atol=1e-14):
            raise RuntimeError("Region/full-image error accounting mismatch")

    predictions_path = output / "predictions_and_masks.npz"
    np.savez_compressed(predictions_path, predictions=predictions, projection_masks=masks, sample_ids=data["sample_ids"])
    with (output / "per_sample.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "status": "completed", "completed_at": datetime.now().astimezone().isoformat(),
        "baseline": "A0", "split": "val", "count": count,
        "git_commit": protocol["git_commit"], "runtime_base_commit": protocol["runtime_base_commit"],
        "model_pt_sha256": protocol["runtime_sha256"]["model.pt"],
        "val_npz_sha256": manifest["splits"]["val"]["sha256"],
        "depth_config": model.network.config,
        "metrics_all_target_pixels": results,
        "region_diagnostics_same_projection_mask": regional_results,
        "projection_coverage": float(masks.mean()), "hole_pixels": int((~masks).sum()),
        "valid_pixels": int(masks.sum()), "changed_valid_rgb_values": changed_valid_values,
        "local_timing": {"model_import_and_load_seconds": load_seconds,
                         "total_model_stage_seconds": sum(batch_seconds),
                         "mean_seconds_per_target": sum(batch_seconds) / count,
                         "batch_stage_seconds": batch_seconds,
                         "note": "run_stages timer includes depth, projection, fill and diagnostic staging; excludes metrics/plotting. Local Windows CPU, not teacher grading."},
        "runtime_bytes": protocol["runtime_bytes"],
        "parameters": sum(p.numel() for p in model.network.parameters()),
        "environment": {"platform": platform.platform(), "cpu": platform.processor(),
                        "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
                        "threads": torch.get_num_threads(), "cuda_available": torch.cuda.is_available()},
        "fixed_indices": list(FIXED_INDICES),
        "prediction_archive_sha256": sha256(predictions_path),
        "limitations": ["Validation only, no public-test or hidden-test evaluation.",
                        "Pixel metrics do not fully measure perceptual realism or temporal consistency.",
                        "Projection mask indicates coverage, not true target-view visibility or correctness.",
                        "A0 is a baseline, not a failed attempt or final coursework submission."],
    }
    # 先保存规范摘要，后续简洁报告从同一份结果派生。
    write_json(output / "summary.json", summary)
    lines = ["# A0 验证集基线", "", f"验证集：{count} 对；全部目标像素参与主指标。", "",
             "| 方法 | PSNR (dB) ↑ | SSIM ↑ | MSE ↓ | MAE ↓ |", "|---|---:|---:|---:|---:|"]
    for name, value in results.items():
        lines.append(f"| {name} | {value['psnr_db']:.4f} | {value['ssim']:.6f} | {value['mse']:.6f} | {value['mae']:.6f} |")
    lines += ["", "空洞/有效区域只是诊断，不替代完整图像评分。区域误差按 RGB 像素数统一累加。", "",
              "| 方法 | 空洞 MSE ↓ | 空洞 MAE ↓ | 有效区域 MSE ↓ |", "|---|---:|---:|---:|"]
    for name, value in regional_results.items():
        lines.append(f"| {name} | {value['holes']['mse']:.6f} | {value['holes']['mae']:.6f} | {value['valid_projection']['mse']:.6f} |")
    lines += ["", f"投影覆盖率：{summary['projection_coverage']:.2%}；填洞改变有效 RGB 值数：{changed_valid_values}。",
              f"本机加载：{load_seconds:.3f} s；模型阶段平均：{sum(batch_seconds)/count:.4f} s/目标图。",
              f"代码：`{protocol['git_commit']}`；权重 SHA256：`{summary['model_pt_sha256']}`。",
              "", "固定观察编号：0、24、48、72、95；并非按效果选择。",
              "此结果是验证集开发记录，不是 self_check 的正式评测报告，也不证明隐藏测试效果。"]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "baselines" / "A0")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.worker:
        evaluate_frozen(output)
        return
    freeze_run(output)
    env = os.environ.copy()
    env.update({"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONIOENCODING": "utf-8"})
    with (output / "run.log").open("w", encoding="utf-8") as stream:
        process = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()), "--worker", "--output", str(output)],
                                   cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, encoding="utf-8", errors="replace")
        for line in process.stdout:
            print(line, end="", flush=True)
            stream.write(line)
            stream.flush()
        status = process.wait()
    if status:
        raise RuntimeError(f"Baseline evaluation failed ({status}); see {output / 'run.log'}")


if __name__ == "__main__":
    main()
