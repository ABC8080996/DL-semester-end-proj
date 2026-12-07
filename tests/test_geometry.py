"""与模型权重无关的几何语义检查：恒等、位移符号、碰撞及填洞不变性。"""
import unittest
import numpy as np

from baseline_geometry import fill_holes, project_rgb


class GeometryChecks(unittest.TestCase):
    def setUp(self):
        self.rgb = np.arange(27, dtype=np.float32).reshape(3, 3, 3) / 27
        self.k = np.eye(3, dtype=np.float32)
        self.pose = np.eye(4, dtype=np.float32)

    def test_identity_and_missing_depth(self):
        depth = np.ones((3, 3), dtype=np.float32)
        depth[1, 1] = 0
        projected, mask, _ = project_rgb(self.rgb, depth, self.k, self.k, self.pose)
        np.testing.assert_array_equal(mask, depth > 0)
        np.testing.assert_array_equal(projected[:, mask], self.rgb[:, mask])

    def test_translation_and_depth_scale(self):
        pose = self.pose.copy()
        pose[0, 3] = 2
        depth = np.ones((3, 3), dtype=np.float32)
        near, near_mask, _ = project_rgb(self.rgb, depth, self.k, self.k, pose)
        far, far_mask, _ = project_rgb(self.rgb, depth * 2, self.k, self.k, pose)
        np.testing.assert_array_equal(near[:, :, 2], self.rgb[:, :, 0])
        np.testing.assert_array_equal(far[:, :, 1:], self.rgb[:, :, :-1])
        self.assertEqual(int(near_mask.sum()), 3)
        self.assertEqual(int(far_mask.sum()), 6)

    def test_z_buffer_retains_nearer_point(self):
        rgb = np.array([[[1, 0]], [[0, 1]], [[0, 0]]], dtype=np.float32)
        depth = np.array([[1, 2]], dtype=np.float32)
        target_k = self.k.copy()
        target_k[0, 0] = 0.1
        projected, mask, z = project_rgb(rgb, depth, self.k, target_k, self.pose)
        self.assertEqual(int(mask.sum()), 1)
        np.testing.assert_array_equal(projected[:, 0, 0], [1, 0, 0])
        self.assertEqual(z[0, 0], 1)

    def test_no_visible_points_has_finite_fallback(self):
        pose = self.pose.copy()
        pose[2, 3] = -2
        projected, mask, _ = project_rgb(self.rgb, np.ones((3, 3)), self.k, self.k, pose)
        self.assertFalse(mask.any())
        np.testing.assert_array_equal(fill_holes(projected, mask, self.rgb), self.rgb)

    def test_fill_preserves_observed_pixels(self):
        mask = np.zeros((3, 3), dtype=bool)
        mask[1, 1] = True
        projected = np.zeros_like(self.rgb)
        projected[:, mask] = self.rgb[:, mask]
        result = fill_holes(projected, mask, self.rgb)
        self.assertTrue(np.isfinite(result).all())
        np.testing.assert_array_equal(result[:, mask], projected[:, mask])
        np.testing.assert_allclose(result, np.broadcast_to(self.rgb[:, 1:2, 1:2], result.shape))


if __name__ == "__main__":
    unittest.main()
