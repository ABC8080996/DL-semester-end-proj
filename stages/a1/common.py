"""A1工程记录与输入缓存的共享约定，不属于预测时必需依赖。"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_A0 = ROOT / "outputs" / "baselines" / "A0" / "runtime"
DEFAULT_CACHE = ROOT / "outputs" / "A1" / "cache"
FILL_CONFIG = {"base_channels": 16, "depth_scale": 20.0}


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def frontend_fingerprint(a0_dir):
    # 不允许A1悄悄换掉深度权重、前处理、投影或第三方实现。
    if sha256(ROOT / "baseline_geometry.py") != sha256(Path(a0_dir) / "baseline_geometry.py"):
        raise ValueError("Project geometry differs from the frozen A0 geometry")
    backbone = Path(__file__).with_name("a0_backbone.py")
    upstream = Path(a0_dir) / "model.py"
    if sha256(backbone) != sha256(upstream):
        raise ValueError("A1 backbone must be the exact frozen A0 source")
    third_party = ROOT / "third_party"
    hashes = {}
    for path in sorted((Path(a0_dir) / "third_party").rglob("*.py")):
        relative = path.relative_to(Path(a0_dir) / "third_party")
        if sha256(third_party / relative) != sha256(path):
            raise ValueError(f"Third-party implementation differs from A0: {relative}")
        hashes[relative.as_posix()] = sha256(path)
    return {"a0_model_pt_sha256": sha256(Path(a0_dir) / "model.pt"),
            "a0_backbone_sha256": sha256(backbone),
            "geometry_sha256": sha256(ROOT / "baseline_geometry.py"), "third_party_py_sha256": hashes}
