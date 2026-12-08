"""A1离线推理：冻结A0深度与几何，仅将填洞替换为SmallHoleUNet。"""
import numpy as np
import torch
from torch import nn

from baseline_geometry import project_rgb
from .a0_backbone import RouteANetwork
from .network import SmallHoleUNet, build_features, compose_rgb


@torch.no_grad()
def project_batch(backbone, images, source_intrinsics, target_intrinsics, target_from_source):
    """前端与A0相同，多返回已计算的目标网格深度；不读取真实深度/目标图。"""
    depths = backbone.estimate_depth(images)
    arrays = [x.detach().cpu().numpy() for x in (images, depths, source_intrinsics, target_intrinsics, target_from_source)]
    source, depth_array, source_k, target_k, poses = arrays
    rgb, masks, target_depth = [], [], []
    for i in range(len(images)):
        projection, mask, z = project_rgb(source[i], depth_array[i], source_k[i], target_k[i], poses[i])
        rgb.append(projection)
        masks.append(mask)
        target_depth.append(z)
    if not rgb:
        return {"depth": depths, "projected": images.clone(),
                "mask": images.new_empty((0, 1, *images.shape[-2:]), dtype=torch.bool),
                "projected_depth": images.new_empty((0, 1, *images.shape[-2:]))}
    return {"depth": depths, "projected": torch.from_numpy(np.stack(rgb)),
            "mask": torch.from_numpy(np.stack(masks))[:, None],
            "projected_depth": torch.from_numpy(np.stack(target_depth))[:, None]}


class A1Network(nn.Module):
    def __init__(self, depth_config, fill_config):
        super().__init__()
        self.backbone = RouteANetwork(depth_config).eval().requires_grad_(False)
        self.hole_filler = SmallHoleUNet(base_channels=fill_config["base_channels"])
        self.depth_scale = float(fill_config["depth_scale"])

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()  # 即使上层切换train，冻结前端仍保持eval。
        return self

    def run_stages(self, images, source_intrinsics, target_intrinsics, target_from_source):
        stages = project_batch(self.backbone, images, source_intrinsics, target_intrinsics, target_from_source)
        if not len(images):
            stages.update(network_rgb=images.clone(), filled=images.clone())
            return stages
        features = build_features(stages["projected"], stages["mask"], stages["projected_depth"], self.depth_scale)
        network_rgb = self.hole_filler(features)
        stages["network_rgb"] = network_rgb
        stages["filled"] = compose_rgb(stages["projected"], network_rgb, stages["mask"])
        return stages

    def forward(self, images, source_intrinsics, target_intrinsics, target_from_source):
        return self.run_stages(images, source_intrinsics, target_intrinsics, target_from_source)["filled"]
