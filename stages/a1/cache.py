"""用冻结A0前端准备train/val缓存；真实目标只存为标签，从不进入前端。"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import Dataset

from .a0_backbone import ViewSynthesizer as A0Synthesizer
from .common import DEFAULT_A0, DEFAULT_CACHE, ROOT, frontend_fingerprint, sha256, write_json
from .pipeline import project_batch


class CachedPairs(Dataset):
    def __init__(self, cache_dir, split):
        cache_dir = Path(cache_dir)
        self.metadata = json.loads((cache_dir / f"{split}.json").read_text(encoding="utf-8"))
        if self.metadata.get("split") != split or self.metadata.get("format") != "a1-projection-cache-v1":
            raise ValueError("Cache split/format mismatch")
        path = cache_dir / f"{split}.npz"
        if sha256(path) != self.metadata["cache_sha256"]:
            raise ValueError("Cache checksum mismatch")
        with np.load(path, allow_pickle=False) as data:
            self.projected = torch.from_numpy(data["projected_rgb"].copy())
            self.mask = torch.from_numpy(data["valid_mask"].copy())
            self.depth = torch.from_numpy(data["projected_depth"].copy())
            self.target = torch.from_numpy(data["target_rgb"].copy())
            self.sample_ids = data["sample_ids"].tolist()
        n, c, h, w = self.projected.shape
        if c != 3 or self.target.shape != self.projected.shape or self.mask.shape != (n, 1, h, w) or self.depth.shape != self.mask.shape:
            raise ValueError("Invalid cache shapes")
        if n != self.metadata["count"] or n != len(self.sample_ids) or self.mask.dtype != torch.bool:
            raise ValueError("Invalid sample count/mask dtype")
        for tensor in (self.projected, self.target, self.depth):
            if tensor.dtype != torch.float32 or not torch.isfinite(tensor).all():
                raise ValueError("Cache must contain finite float32 values")
        if not ((self.target >= 0) & (self.target <= 1)).all():
            raise ValueError("Targets must be RGB in [0,1]")

    def __len__(self):
        return len(self.projected)

    def __getitem__(self, index):
        return self.projected[index], self.mask[index], self.depth[index], self.target[index]


def prepare_split(a0, a0_dir, output, split, limit, frontend):
    manifest = json.loads((ROOT / "depth_data" / "manifest.json").read_text(encoding="utf-8"))
    path = ROOT / "depth_data" / manifest["splits"][split]["file"]
    data_sha = sha256(path)
    if data_sha != manifest["splits"][split]["sha256"]:
        raise ValueError("Course data checksum mismatch")
    started = time.perf_counter()
    with np.load(path, allow_pickle=False) as data:
        # 刻意不访问 source_depths：网络输入只由源RGB和相机参数构成。
        total = len(data["sample_ids"])
        count = min(limit, total) if limit else total
        source = data["source_images"][:count].astype(np.float32) / 255
        target = data["target_images"][:count].astype(np.float32) / 255
        ids = data["sample_ids"][:count]
        cameras = [torch.from_numpy(data[name][:count].astype(np.float32))
                   for name in ("source_intrinsics", "target_intrinsics", "target_from_source")]
    projections, masks, depths = [], [], []
    for start in range(0, count, 8):
        end = min(start + 8, count)
        with torch.inference_mode():
            stages = project_batch(a0.network, torch.from_numpy(source[start:end]), *(item[start:end] for item in cameras))
        projections.append(stages["projected"].numpy())
        masks.append(stages["mask"].numpy())
        depths.append(stages["projected_depth"].numpy())
        print(f"Cache {split}: {end}/{count}", flush=True)
    projected = np.concatenate(projections)
    mask = np.concatenate(masks)
    z = np.concatenate(depths)
    a0_validation_match = None
    evidence = a0_dir.parent / "predictions_and_masks.npz"
    if split == "val" and evidence.is_file():
        from baseline_geometry import fill_holes
        with np.load(evidence, allow_pickle=False) as data:
            if not np.array_equal(data["projection_masks"][:count], mask[:, 0]):
                raise ValueError("Projection masks differ from frozen A0 validation")
            reference = data["predictions"][:count]
        for index in range(count):
            reproduced = fill_holes(projected[index], mask[index, 0], fallback=source[index])
            if not np.array_equal(reproduced, reference[index]):
                raise ValueError("Cached frontend cannot reproduce A0 validation output")
        a0_validation_match = True
    cache_path = output / f"{split}.npz"
    np.savez_compressed(cache_path, projected_rgb=projected, valid_mask=mask,
                        projected_depth=z, target_rgb=target, sample_ids=ids)
    metadata = {
        "format": "a1-projection-cache-v1", "split": split, "count": count, "source_count": total,
        "partial_for_smoke_only": count != total, "created_at": datetime.now().astimezone().isoformat(),
        "source_npz_sha256": data_sha, "frontend": frontend,
        "depth_config": a0.network.config, "cache_sha256": sha256(cache_path),
        "elapsed_seconds": time.perf_counter() - started,
        "a0_validation_outputs_exact_match": a0_validation_match,
        "prediction_inputs": ["source_images", "source_intrinsics", "target_intrinsics", "target_from_source"],
        "target_usage": "Training/validation label only. No source_depths read.",
        "projection_coverage": float(mask.mean()),
    }
    write_json(output / f"{split}.json", metadata)
    print(f"Saved {cache_path} ({metadata['elapsed_seconds']:.2f}s)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a0", type=Path, default=DEFAULT_A0)
    parser.add_argument("--output", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--limit-train", type=int, default=0, help="0=完整数据；正数仅供小规模核验")
    parser.add_argument("--limit-val", type=int, default=0)
    args = parser.parse_args()
    if min(args.limit_train, args.limit_val) < 0:
        parser.error("Limits must be nonnegative")
    output, a0_dir = args.output.resolve(), args.a0.resolve()
    if output.exists():
        parser.error("Output exists; use a fresh cache directory to preserve provenance")
    frontend = frontend_fingerprint(a0_dir)
    a0 = A0Synthesizer()
    a0.load_model(a0_dir / "model.pt")
    output.mkdir(parents=True)
    for split, limit in (("train", args.limit_train), ("val", args.limit_val)):
        prepare_split(a0, a0_dir, output, split, limit, frontend)


if __name__ == "__main__":
    main()
