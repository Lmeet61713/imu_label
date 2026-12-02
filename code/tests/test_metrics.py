# -*- coding: utf-8 -*-
import unittest

import torch

from night_imu.eval.metrics import masked_mse, per_channel_r2, r2


class TestMetrics(unittest.TestCase):
    def test_masked_mse(self):
        pred = torch.zeros(1, 2, 1)
        target = torch.ones(1, 2, 1)
        mask = torch.tensor([[True, False]])
        self.assertAlmostEqual(masked_mse(pred, target, mask), 1.0, places=5)

    def test_r2(self):
        target = torch.tensor([[[1.0], [2.0], [3.0]]])
        pred = target.clone()
        mask = torch.ones(1, 3, dtype=torch.bool)
        self.assertAlmostEqual(r2(pred, target, mask), 1.0, places=5)
        pred2 = torch.zeros_like(target)
        self.assertLess(r2(pred2, target, mask), 0.5)
        self.assertEqual(len(per_channel_r2(pred, target, mask)), 1)


if __name__ == "__main__":
    unittest.main()
