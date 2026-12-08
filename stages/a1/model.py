"""A1课程预测接口。由export.py组装到独立目录，不替换根目录A0接口。"""
import torch

from .pipeline import A1Network


class ViewSynthesizer:
    def load_model(self, path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint.get("format") != "view-synthesis-a1-v1":
            raise ValueError("Expected an exported A1 checkpoint")
        self.network = A1Network(checkpoint["depth_config"], checkpoint["fill_config"])
        self.network.backbone.depth_model.load_state_dict(checkpoint["depth_state_dict"], strict=True)
        self.network.hole_filler.load_state_dict(checkpoint["fill_state_dict"], strict=True)
        self.network.eval().requires_grad_(False)

    @torch.inference_mode()
    def predict(self, images, source_intrinsics, target_intrinsics, target_from_source):
        if not hasattr(self, "network"):
            raise RuntimeError("Call load_model before predict")
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("Expected RGB [N,3,H,W]")
        count = len(images)
        for tensor, shape in zip((source_intrinsics, target_intrinsics, target_from_source),
                                 ((count, 3, 3), (count, 3, 3), (count, 4, 4))):
            if tuple(tensor.shape) != shape:
                raise ValueError(f"Expected camera shape {shape}")
        for tensor in (images, source_intrinsics, target_intrinsics, target_from_source):
            if tensor.device.type != "cpu" or tensor.dtype != torch.float32 or not torch.isfinite(tensor).all():
                raise ValueError("Expected finite CPU float32 inputs")
        return self.network(images, source_intrinsics, target_intrinsics, target_from_source)
