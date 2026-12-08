"""可离线 CPU 推理的路线 A：预训练米制深度 -> 几何投影 -> 简单填洞。"""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from baseline_geometry import fill_holes, project_rgb
from third_party.depth_anything_v2.dpt import DepthAnythingV2


class RouteANetwork(nn.Module):
    """所有预测参数都在 depth_model 子模块内；当前版本没有本地训练。"""
    def __init__(self, config):
        super().__init__()
        self.config = dict(config)
        self.depth_model = DepthAnythingV2(
            encoder="vits", features=64, out_channels=[48, 96, 192, 384],
            max_depth=config["max_depth"],
        )
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def estimate_depth(self, images):
        """NCHW RGB [0,1] -> NHW 米制深度。内部逐张运行，控制 CPU 峰值内存。"""
        height, width = images.shape[-2:]
        scale = self.config["input_short_side"] / min(height, width)
        size = tuple(max(14, int(round(d * scale / 14)) * 14) for d in (height, width))
        depths = []
        unique_images, unique_depths = [], []
        for image in images:
            # make_demo 一个 batch 中同一源图有多个相机位姿；深度只与源图有关。
            match = next((i for i, previous in enumerate(unique_images) if torch.equal(image, previous)), None)
            if match is not None:
                depths.append(unique_depths[match])
                continue
            resized = F.interpolate(image[None], size=size, mode="bicubic", align_corners=False)
            normalized = (resized - self.mean) / self.std
            predicted = self.depth_model(normalized)
            depth = F.interpolate(predicted[:, None], size=(height, width), mode="bilinear", align_corners=True)[0, 0]
            depth = depth.clamp(min=self.config["min_depth"], max=self.config["max_depth"])
            unique_images.append(image)
            unique_depths.append(depth)
            depths.append(depth)
        return torch.stack(depths) if depths else images.new_empty((0, height, width))

    def run_stages(self, images, source_intrinsics, target_intrinsics, target_from_source):
        """显式保留三阶段结果，供课堂观察；预测不读取任何数据集文件。"""
        depths = self.estimate_depth(images)
        source = images.detach().cpu().numpy()
        depth_array = depths.detach().cpu().numpy()
        source_k = source_intrinsics.detach().cpu().numpy()
        target_k = target_intrinsics.detach().cpu().numpy()
        poses = target_from_source.detach().cpu().numpy()
        projections, masks, filled = [], [], []
        for i in range(len(images)):
            projected, mask, _ = project_rgb(source[i], depth_array[i], source_k[i], target_k[i], poses[i])
            result = fill_holes(projected, mask, fallback=source[i])
            projections.append(projected)
            masks.append(mask)
            filled.append(result)
        if not filled:
            return {"depth": depths, "projected": images.clone(),
                    "mask": torch.empty_like(depths, dtype=torch.bool), "filled": images.clone()}
        return {
            "depth": depths,
            "projected": torch.from_numpy(np.stack(projections)),
            "mask": torch.from_numpy(np.stack(masks)),
            "filled": torch.from_numpy(np.stack(filled)).clamp(0, 1),
        }

    def forward(self, images, source_intrinsics, target_intrinsics, target_from_source):
        return self.run_stages(images, source_intrinsics, target_intrinsics, target_from_source)["filled"]


class ViewSynthesizer:
    def load_model(self, path):
        # 仅从 path 读取本地 checkpoint；不下载、不依赖机器上的绝对路径。
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint.get("format") != "view-synthesis-baseline-v1":
            raise ValueError("Unsupported checkpoint format; run tools/prepare_model.py.")
        self.network = RouteANetwork(checkpoint["config"])
        self.network.depth_model.load_state_dict(checkpoint["depth_state_dict"], strict=True)
        self.network.eval().requires_grad_(False)

    @torch.inference_mode()
    def predict(self, images, source_intrinsics, target_intrinsics, target_from_source):
        if not hasattr(self, "network"):
            raise RuntimeError("Call load_model(path) before predict().")
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("images must have shape (N,3,H,W).")
        count = len(images)
        expected = ((count, 3, 3), (count, 3, 3), (count, 4, 4))
        for tensor, shape in zip((source_intrinsics, target_intrinsics, target_from_source), expected):
            if tuple(tensor.shape) != shape:
                raise ValueError(f"Camera tensor must have shape {shape}.")
        for tensor in (images, source_intrinsics, target_intrinsics, target_from_source):
            if tensor.device.type != "cpu" or tensor.dtype != torch.float32:
                raise ValueError("Inputs must be CPU float32 tensors.")
            if not torch.isfinite(tensor).all():
                raise ValueError("Inputs must be finite.")
        return self.network(images, source_intrinsics, target_intrinsics, target_from_source)
