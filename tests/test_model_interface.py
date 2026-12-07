"""有限的真实权重检查：批次一致性、相机控制和恒等结果；不是质量评测。"""
from pathlib import Path
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless((ROOT / "model.pt").is_file(), "Prepare official weights first")
class InterfaceChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from model import ViewSynthesizer
        cls.model = ViewSynthesizer()
        cls.model.load_model(ROOT / "model.pt")
        with np.load(ROOT / "depth_data" / "val.npz", allow_pickle=False) as data:
            cls.images = torch.from_numpy(data["source_images"][:2].copy().astype(np.float32) / 255)
            cls.ks = torch.from_numpy(data["source_intrinsics"][:2].copy())
            cls.kt = torch.from_numpy(data["target_intrinsics"][:2].copy())
            cls.poses = torch.from_numpy(data["target_from_source"][:2].copy())

    def test_batch_sizes_consistency_and_camera_control(self):
        before = torch.get_num_threads()
        single = self.model.predict(self.images[:1], self.ks[:1], self.kt[:1], self.poses[:1])
        pair = self.model.predict(self.images, self.ks, self.kt, self.poses)
        torch.testing.assert_close(single, pair[:1], rtol=0, atol=0)
        # 同一图片的 8 个相机条件：检查批次大小 8、恒等和改变内参的路径。
        images = self.images[:1].repeat(8, 1, 1, 1)
        ks = self.ks[:1].repeat(8, 1, 1)
        kt = ks.clone()
        poses = torch.eye(4).repeat(8, 1, 1)
        poses[1, 0, 3] = 0.05
        poses[2, 0, 3] = -0.05
        kt[3, 0, 2] += 1
        output = self.model.predict(images, ks, kt, poses)
        self.assertEqual(tuple(output.shape), (8, 3, 120, 160))
        self.assertEqual(output.dtype, torch.float32)
        self.assertEqual(output.device.type, "cpu")
        self.assertTrue(torch.isfinite(output).all())
        self.assertTrue(((output >= 0) & (output <= 1)).all())
        torch.testing.assert_close(output[0], images[0], rtol=0, atol=0)
        self.assertGreater(float((output[1] - output[2]).abs().mean()), 1e-4)
        torch.testing.assert_close(output[3, :, :, 1:], images[3, :, :, :-1], rtol=0, atol=0)
        self.assertEqual(torch.get_num_threads(), before)
        self.assertIsInstance(self.model.network, torch.nn.Module)
        self.assertFalse(self.model.network.training)


if __name__ == "__main__":
    unittest.main()
