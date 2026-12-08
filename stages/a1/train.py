"""训练A1补全模块；从缓存读入，冻结深度/投影，不改根目录model.pt。"""
import argparse
import copy
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import platform
import random
import subprocess
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from baseline_geometry import fill_holes
from .cache import CachedPairs
from .common import DEFAULT_CACHE, FILL_CONFIG, ROOT, sha256, write_json
from .network import SmallHoleUNet, build_features, compose_rgb
from .objective import hole_mse


def one_update(network, optimizer, projected, mask, depth, target, depth_scale):
    """重点阅读：前馈 -> loss -> backward -> optimizer.step。无空洞时不更新。"""
    optimizer.zero_grad(set_to_none=True)
    if bool(mask.all()):
        return None
    features = build_features(projected, mask, depth, depth_scale)
    network_rgb = network(features)
    loss = hole_mse(network_rgb, target, mask)
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite training loss")
    loss.backward()
    optimizer.step()
    return float(loss.detach())


@torch.no_grad()
def validate(network, data, batch_size, depth_scale):
    network.eval()
    squared_full = squared_holes = absolute_holes = 0.0
    full_values = hole_values = 0
    for projected, mask, depth, target in DataLoader(data, batch_size=batch_size, shuffle=False):
        raw = network(build_features(projected, mask, depth, depth_scale))
        output = compose_rgb(projected, raw, mask)
        difference = (output - target).double()
        squared_full += float(difference.square().sum())
        full_values += difference.numel()
        hole_error = difference[(~mask).expand_as(difference)]
        squared_holes += float(hole_error.square().sum())
        absolute_holes += float(hole_error.abs().sum())
        hole_values += hole_error.numel()
        if not torch.equal(output[mask.expand_as(output)], projected[mask.expand_as(projected)]):
            raise RuntimeError("A1 altered a valid projection pixel")
    full_mse = squared_full / full_values
    return {"full_mse": full_mse, "full_psnr_db": -10 * math.log10(full_mse) if full_mse else None,
            "hole_mse": squared_holes / hole_values if hole_values else None,
            "hole_mae": absolute_holes / hole_values if hole_values else None}


def a0_on_same_cache(data):
    total, hole_total, count, hole_count = 0.0, 0.0, 0, 0
    for projected, mask, _, target in data:
        # 有源点时与A0严格相同；无投影源点需原源图回退，本缓存不含源图，因此拒绝此特殊样本。
        if not mask.any():
            raise ValueError("A0 comparison requires source fallback for a completely empty projection")
        filled = torch.from_numpy(fill_holes(projected.numpy(), mask[0].numpy(), projected.numpy()))
        difference = (filled - target).double()
        total += float(difference.square().sum())
        count += difference.numel()
        hole_error = difference[(~mask).expand_as(difference)]
        hole_total += float(hole_error.square().sum())
        hole_count += hole_error.numel()
    return {"full_mse": total / count, "hole_mse": hole_total / hole_count if hole_count else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "A1" / "runs" / "first")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoke-test", action="store_true", help="允许不完整缓存，标记为程序核验而非质量实验")
    args = parser.parse_args()
    if args.epochs <= 0 or args.batch_size <= 0 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("epochs/batch-size/lr must be positive")
    output = args.output.resolve()
    if output.exists():
        parser.error("Run directory exists; choose a new name to preserve experiment records")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    train_data, val_data = CachedPairs(args.cache, "train"), CachedPairs(args.cache, "val")
    if train_data.metadata["frontend"] != val_data.metadata["frontend"]:
        raise ValueError("Train/val must use the same frozen frontend")
    if not args.smoke_test and (len(train_data) != 368 or len(val_data) != 96
                               or any(d.metadata["partial_for_smoke_only"] for d in (train_data, val_data))):
        parser.error("A real A1 run requires complete 368/96 train/val caches; use --smoke-test only for plumbing")
    config = dict(FILL_CONFIG)
    network = SmallHoleUNet(config["base_channels"])
    optimizer = torch.optim.Adam(network.parameters(), lr=args.lr)
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=0, generator=generator)
    output.mkdir(parents=True)
    record = {
        "stage": "A1", "purpose": "smoke-test-not-quality" if args.smoke_test else "learned-hole-fill-experiment",
        "started_at": datetime.now().astimezone().isoformat(),
        "epochs": args.epochs, "batch_size": args.batch_size, "learning_rate": args.lr, "optimizer": "Adam",
        "seed": args.seed, "loss": "hole RGB MSE, pooled across batch, denominator=3*hole_pixels",
        "fill_config": config, "fill_parameters": sum(p.numel() for p in network.parameters()),
        "device": "cpu", "cpu": platform.processor(), "platform": platform.platform(),
        "python": platform.python_version(), "torch": str(torch.__version__), "numpy": np.__version__,
        "threads": torch.get_num_threads(), "frontend": train_data.metadata["frontend"],
        "depth_config": train_data.metadata["depth_config"],
        "train_cache": train_data.metadata, "val_cache": val_data.metadata,
        "stage_code_sha256": {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "git_status": subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True),
        "checkpoint_selection": "Lowest validation hole MSE; no test data; A0 remains the fallback until comparison.",
    }
    write_json(output / "config.json", record)
    baseline = a0_on_same_cache(val_data)
    initial = validate(network, val_data, args.batch_size, config["depth_scale"])
    history, best, updates = [], float("inf"), 0
    initial_parameters = {name: value.detach().clone() for name, value in network.named_parameters()}
    started = time.perf_counter()
    with (output / "train.log").open("w", encoding="utf-8") as log:
        def emit(value):
            line = json.dumps(value, ensure_ascii=False, allow_nan=False)
            print(line, flush=True)
            log.write(line + "\n")
            log.flush()
        emit({"config": record, "a0_on_same_validation": baseline, "untrained_validation": initial})
        for epoch in range(1, args.epochs + 1):
            epoch_started = time.perf_counter()
            network.train()
            squared_sum, rgb_holes, skipped = 0.0, 0, 0
            for projected, mask, depth, target in loader:
                loss_value = one_update(network, optimizer, projected, mask, depth, target, config["depth_scale"])
                if loss_value is None:
                    skipped += 1
                    continue
                hole_count = 3 * int((~mask).sum())
                squared_sum += loss_value * hole_count
                rgb_holes += hole_count
                updates += 1
            validation = validate(network, val_data, args.batch_size, config["depth_scale"])
            if validation["hole_mse"] is None:
                raise ValueError("No validation holes to select a fill checkpoint")
            row = {"epoch": epoch, "train_hole_mse": squared_sum / rgb_holes if rgb_holes else None,
                   "val_hole_mse": validation["hole_mse"], "val_hole_mae": validation["hole_mae"],
                   "val_full_mse": validation["full_mse"], "val_full_psnr_db": validation["full_psnr_db"],
                   "epoch_seconds": time.perf_counter() - epoch_started,
                   "optimizer_updates_so_far": updates, "skipped_no_hole_batches": skipped}
            history.append(row)
            state = {name: value.detach().cpu().clone() for name, value in network.state_dict().items()}
            checkpoint = {"format": "a1-fill-training-v1", "fill_config": config, "fill_state_dict": state,
                          "epoch": epoch, "optimizer_updates": updates, "validation": validation,
                          "purpose": record["purpose"], "frontend": record["frontend"],
                          "depth_config": record["depth_config"], "training_config": record,
                          "optimizer_state_dict": copy.deepcopy(optimizer.state_dict())}
            torch.save(checkpoint, output / "last.pt")
            if validation["hole_mse"] < best:
                best = validation["hole_mse"]
                torch.save(checkpoint, output / "best.pt")
            emit(row)
            with (output / "history.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
                writer.writerows(history)
        changed = any(not torch.equal(initial_parameters[name], value.detach()) for name, value in network.named_parameters())
        summary = {"status": "completed", "purpose": record["purpose"], "epochs": args.epochs,
                   "optimizer_updates": updates, "parameters_changed": changed,
                   "training_and_validation_seconds": time.perf_counter() - started,
                   "a0_on_same_validation": baseline, "untrained_validation": initial,
                   "best_val_hole_mse": best, "recorded_configuration": "config.json",
                   "note": "Smoke runs verify code only. No claims about validation improvement or final model selection." if args.smoke_test
                   else "Candidate only: compare full course metrics, fixed panels, GIF and runtime before adopting."}
        write_json(output / "summary.json", summary)
        emit(summary)


if __name__ == "__main__":
    main()
