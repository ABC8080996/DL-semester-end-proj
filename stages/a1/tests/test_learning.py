"""检验A1的数学含义与学习边界，不测试是否获得了更好的场景内容。"""
import unittest

import torch

from stages.a1.network import SmallHoleUNet, build_features, compose_rgb
from stages.a1.objective import hole_mse
from stages.a1.train import one_update


class LearningChecks(unittest.TestCase):
    def test_mse_denominator_and_masked_gradient(self):
        # 第0像素是有效区域，不贡献梯度；第1像素三通道的平方差为1、4、4。
        prediction = torch.tensor([[[[9., 1.]], [[9., 2.]], [[9., 2.]]]], requires_grad=True)
        mask = torch.tensor([[[[True, False]]]])
        loss = hole_mse(prediction, torch.zeros_like(prediction), mask)
        self.assertEqual(float(loss.detach()), 3.)  # (1+4+4)/(3*1)
        loss.backward()
        torch.testing.assert_close(prediction.grad[0, :, 0, 0], torch.zeros(3), rtol=0, atol=0)
        torch.testing.assert_close(prediction.grad[0, :, 0, 1], torch.tensor([2/3, 4/3, 4/3]))

    def test_feature_order_and_target_depth_units(self):
        rgb = torch.zeros(1, 3, 1, 2)  # 有效黑色仍保留mask=1。
        mask = torch.tensor([[[[True, False]]]])
        depth = torch.tensor([[[[10., 999.]]]])
        features = build_features(rgb, mask, depth)
        self.assertEqual(tuple(features.shape), (1, 5, 1, 2))
        torch.testing.assert_close(features[0, 3, 0], torch.tensor([1., 0.]), rtol=0, atol=0)
        torch.testing.assert_close(features[0, 4, 0], torch.tensor([.5, 0.]), rtol=0, atol=0)

    def test_composition_preserves_known_colors(self):
        projected = torch.rand(2, 3, 8, 9)
        candidate = torch.rand_like(projected)
        mask = torch.rand(2, 1, 8, 9) > .5
        output = compose_rgb(projected, candidate, mask)
        self.assertTrue(torch.equal(output[mask.expand_as(output)], projected[mask.expand_as(projected)]))
        self.assertTrue(torch.equal(output[(~mask).expand_as(output)], candidate[(~mask).expand_as(candidate)]))

    def test_unet_odd_image_size(self):
        net = SmallHoleUNet()
        output = net(torch.rand(2, 5, 13, 17))
        self.assertEqual(tuple(output.shape), (2, 3, 13, 17))
        self.assertTrue(torch.isfinite(output).all())
        self.assertTrue(((output >= 0) & (output <= 1)).all())

    def test_empty_holes_have_zero_loss_and_no_adam_update(self):
        torch.manual_seed(0)
        net = SmallHoleUNet()
        optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
        rgb = torch.rand(1, 3, 8, 8)
        depth = torch.ones(1, 1, 8, 8)
        # 先更新一次建立Adam动量，再检查无空洞时连动量更新也不会发生。
        one_update(net, optimizer, rgb, torch.zeros_like(depth, dtype=torch.bool), depth, rgb, 20.)
        saved = [p.detach().clone() for p in net.parameters()]
        steps = [state["step"].clone() for state in optimizer.state.values()]
        valid = torch.ones_like(depth, dtype=torch.bool)
        self.assertIsNone(one_update(net, optimizer, rgb, valid, depth, rgb, 20.))
        self.assertTrue(all(torch.equal(p, before) for p, before in zip(net.parameters(), saved)))
        self.assertTrue(all(torch.equal(state["step"], step) for state, step in zip(optimizer.state.values(), steps)))
        candidate = torch.rand_like(rgb, requires_grad=True)
        loss = hole_mse(candidate, rgb, valid)
        self.assertEqual(float(loss.detach()), 0.)
        loss.backward()
        self.assertEqual(int(torch.count_nonzero(candidate.grad)), 0)


if __name__ == "__main__":
    unittest.main()
