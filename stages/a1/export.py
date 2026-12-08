"""将已训练补全权重与冻结A0深度打包为独立课程接口目录，不覆盖A0。"""
import argparse
from pathlib import Path
import shutil

import torch

from .common import DEFAULT_A0, ROOT, frontend_fingerprint, sha256, write_json
from .network import SmallHoleUNet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--a0", type=Path, default=DEFAULT_A0)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "A1" / "runtime")
    parser.add_argument("--allow-smoke", action="store_true", help="仅验证导出/加载；明确允许不具备质量意义的核验权重")
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint.get("format") != "a1-fill-training-v1" or checkpoint.get("optimizer_updates", 0) <= 0:
        parser.error("Expected a checkpoint with actual optimizer updates")
    if checkpoint["purpose"] == "smoke-test-not-quality" and not args.allow_smoke:
        parser.error("Smoke weights are not a trained quality candidate; use --allow-smoke only for verification")
    a0_dir, output = args.a0.resolve(), args.output.resolve()
    if output.exists():
        parser.error("Refusing to overwrite an existing runtime directory")
    frontend = frontend_fingerprint(a0_dir)
    if checkpoint["frontend"] != frontend:
        parser.error("Training frontend does not match the frozen A0 used for export")
    expected_code = checkpoint["training_config"]["stage_code_sha256"]
    for name in ("network.py", "objective.py", "pipeline.py", "a0_backbone.py", "model.py"):
        if sha256(Path(__file__).with_name(name)) != expected_code[name]:
            parser.error(f"Stage code changed after training: {name}")
    # 先验证补全参数形状，避免生成一个无法加载的目录。
    probe = SmallHoleUNet(checkpoint["fill_config"]["base_channels"])
    probe.load_state_dict(checkpoint["fill_state_dict"], strict=True)
    a0 = torch.load(a0_dir / "model.pt", map_location="cpu", weights_only=True)
    if a0["config"] != checkpoint["depth_config"]:
        parser.error("Depth configuration mismatch")
    output.mkdir(parents=True)
    runtime_stage = output / "stages" / "a1"
    runtime_stage.mkdir(parents=True)
    (output / "stages" / "__init__.py").write_text("", encoding="utf-8")
    for name in ("__init__.py", "network.py", "pipeline.py", "a0_backbone.py", "model.py"):
        shutil.copy2(Path(__file__).with_name(name), runtime_stage / name)
    shutil.copy2(a0_dir / "baseline_geometry.py", output / "baseline_geometry.py")
    shutil.copytree(a0_dir / "third_party", output / "third_party", ignore=shutil.ignore_patterns("__pycache__"))
    (output / "model.py").write_text("from stages.a1.model import ViewSynthesizer\n", encoding="utf-8")
    torch.save({"format": "view-synthesis-a1-v1", "depth_config": a0["config"],
                "depth_state_dict": a0["depth_state_dict"], "fill_config": checkpoint["fill_config"],
                "fill_state_dict": checkpoint["fill_state_dict"],
                "purpose": checkpoint["purpose"], "source_fill_checkpoint_sha256": sha256(args.checkpoint)},
               output / "model.pt")
    write_json(output / "A1_PROVENANCE.json", {
        "stage": "A1", "purpose": checkpoint["purpose"], "epoch": checkpoint["epoch"],
        "fill_checkpoint_sha256": sha256(args.checkpoint), "frontend": frontend,
        "fill_config": checkpoint["fill_config"], "training_validation": checkpoint["validation"],
        "runtime_model_sha256": sha256(output / "model.pt"),
        "note": "A1 candidate only. Unchanged A0 depth/projection; only hole filling learned. Smoke weights are not quality results.",
    })
    print("Exported:", output)
    print("Purpose:", checkpoint["purpose"])
    print("Use make_demo.py --submission", output)


if __name__ == "__main__":
    main()
