"""只在空洞上计算 RGB MSE；训练时无空洞的批次要跳过 optimizer.step。"""
import torch


def hole_mse(network_rgb, target_rgb, valid_mask):
    if network_rgb.shape != target_rgb.shape or valid_mask.shape != network_rgb[:, :1].shape:
        raise ValueError("Expected RGB[B,3,H,W] and mask[B,1,H,W]")
    if network_rgb.shape[1] != 3:
        raise ValueError("Expected 3 RGB channels")
    # 先扩展为3通道，所以分母holes.sum()已经等于3*空洞像素数。
    holes = (~valid_mask.bool()).expand_as(network_rgb)
    error = torch.where(holes, network_rgb - target_rgb, torch.zeros_like(network_rgb))
    # 没有空洞时返回可微的0，不除零；调用者另外跳过更新（包括Adam动量）。
    return error.square().sum() / holes.sum().clamp_min(1)
