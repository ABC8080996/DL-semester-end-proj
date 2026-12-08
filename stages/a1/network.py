"""小型 U-Net 风格补全网络，以及训练/推理共享的输入和合成规则。"""
import torch
from torch import nn
import torch.nn.functional as F


def build_features(projected_rgb, valid_mask, projected_depth, depth_scale=20.0):
    """目标图像网格：RGB(3) + 有效 mask(1) + 归一化投影 Z 深度(1)。"""
    if valid_mask.shape != projected_rgb[:, :1].shape or projected_depth.shape != valid_mask.shape:
        raise ValueError("Expected RGB[B,3,H,W], mask/depth[B,1,H,W].")
    if depth_scale <= 0:
        raise ValueError("depth_scale must be positive")
    mask = valid_mask.bool()
    # 不用RGB是否为零判断空洞；黑色物体也可能是有效观测。
    rgb = torch.where(mask, projected_rgb, torch.zeros_like(projected_rgb))
    depth = torch.where(mask, projected_depth / depth_scale, torch.zeros_like(projected_depth)).clamp(0, 1)
    return torch.cat((rgb, mask.to(rgb.dtype), depth), dim=1)


def compose_rgb(projected_rgb, network_rgb, valid_mask):
    """I_out = M*I_projected + (1-M)*I_network，保持有效像素逐值相同。"""
    if projected_rgb.shape != network_rgb.shape or valid_mask.shape != projected_rgb[:, :1].shape:
        raise ValueError("Mismatched RGB/mask shapes")
    return torch.where(valid_mask.bool(), projected_rgb, network_rgb)


class ConvPair(nn.Sequential):
    def __init__(self, incoming, outgoing):
        super().__init__(
            nn.Conv2d(incoming, outgoing, 3, padding=1, bias=False),
            nn.GroupNorm(4, outgoing), nn.ReLU(inplace=True),
            nn.Conv2d(outgoing, outgoing, 3, padding=1, bias=False),
            nn.GroupNorm(4, outgoing), nn.ReLU(inplace=True),
        )


class SmallHoleUNet(nn.Module):
    """[B,5,H,W] -> I_network[B,3,H,W]；不在此类里替换有效像素。"""
    def __init__(self, base_channels=16):
        super().__init__()
        if base_channels < 4 or base_channels % 4:
            raise ValueError("base_channels must be a positive multiple of 4")
        c = base_channels
        self.encoder1 = ConvPair(5, c)
        self.encoder2 = ConvPair(c, c * 2)
        self.bottleneck = ConvPair(c * 2, c * 4)
        self.decoder2 = ConvPair(c * 6, c * 2)
        self.decoder1 = ConvPair(c * 3, c)
        self.output = nn.Conv2d(c, 3, 1)

    def forward(self, features):
        if features.ndim != 4 or features.shape[1] != 5 or min(features.shape[-2:]) < 4:
            raise ValueError("Expected [B,5,H,W], H/W at least 4")
        # 核心阅读点：降低分辨率以汇总上下文，再恢复分辨率并接回细节。
        skip1 = self.encoder1(features)                         # [B,16,H,W]
        skip2 = self.encoder2(F.avg_pool2d(skip1, 2))           # [B,32,H/2,W/2]
        hidden = self.bottleneck(F.avg_pool2d(skip2, 2))        # [B,64,H/4,W/4]
        up2 = F.interpolate(hidden, size=skip2.shape[-2:], mode="bilinear", align_corners=False)
        decoded2 = self.decoder2(torch.cat((up2, skip2), dim=1))
        up1 = F.interpolate(decoded2, size=skip1.shape[-2:], mode="bilinear", align_corners=False)
        decoded1 = self.decoder1(torch.cat((up1, skip1), dim=1))
        return torch.sigmoid(self.output(decoded1))            # RGB候选值，范围[0,1]
