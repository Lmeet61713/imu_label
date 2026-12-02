# -*- coding: utf-8 -*-
"""同类插值增强：形状、掩码并集、单侧有效保真、确定性、multi 聚合。"""
from __future__ import annotations

import unittest

import numpy as np

from night_imu.data.augment import (
    AugmentConfig,
    WindowAugmenter,
    mix_multi,
    mix_pair,
)


def _arr(seed=0, n=120):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, 6)).astype(np.float32)


class TestAugment(unittest.TestCase):
    def test_pair_modes_shape_and_mask_or(self):
        x1, x2 = _arr(1), _arr(2)
        v1 = np.ones(120, np.uint8)
        v2 = np.ones(120, np.uint8); v2[60:] = 0
        for mode in ("linear", "nonlinear", "local"):
            x, v = mix_pair(x1, v1, x2, v2, mode, np.random.default_rng(0))
            self.assertEqual(x.shape, (120, 6))
            self.assertEqual(v.shape, (120,))
            np.testing.assert_array_equal(v, (v1 | v2))

    def test_only_one_side_valid_kept(self):
        x1, x2 = _arr(3), _arr(4)
        v1 = np.zeros(120, np.uint8); v1[:40] = 1
        v2 = np.zeros(120, np.uint8); v2[40:] = 1
        x, v = mix_pair(x1, v1, x2, v2, "linear", np.random.default_rng(0),
                        AugmentConfig(lam=(0.5, 0.5)))
        np.testing.assert_allclose(x[:40], x1[:40], atol=1e-6)
        np.testing.assert_allclose(x[40:], x2[40:], atol=1e-6)
        self.assertEqual(int(v.sum()), 120)

    def test_linear_half_mix(self):
        x1 = np.ones((120, 6), np.float32)
        x2 = np.full((120, 6), 3.0, np.float32)
        x, _ = mix_pair(x1, np.ones(120, np.uint8), x2, np.ones(120, np.uint8),
                        "linear", np.random.default_rng(0),
                        AugmentConfig(lam=(0.5, 0.5)))
        np.testing.assert_allclose(x, 2.0, atol=1e-6)

    def test_local_keeps_outside(self):
        x1, x2 = _arr(5), _arr(6)
        v = np.ones(120, np.uint8)
        x, _ = mix_pair(x1, v, x2, v, "local", np.random.default_rng(7),
                        AugmentConfig(local_span=(20, 20)))
        outside = np.ones(120, bool)
        # 至少有一部分保持 x1（区间外）
        self.assertTrue((np.abs(x - x1) < 1e-6).any())

    def test_multi_aggregate(self):
        x1, x2 = _arr(8), _arr(9)
        v = np.ones(120, np.uint8)
        x, valid = mix_multi([x1, x2], [v, v], np.random.default_rng(0))
        self.assertEqual(x.shape, (120, 6))
        self.assertEqual(int(valid.sum()), 120)
        # 两个相同样本时，聚合结果等于自身
        x3, _ = mix_multi([x1, x1, x1], [v, v, v], np.random.default_rng(0))
        np.testing.assert_allclose(x3, x1, atol=1e-6)

    def test_deterministic(self):
        cfg = {"enable": True, "p": 1.0, "seed": 11,
               "modes": {"linear": 1.0}}
        a = WindowAugmenter(cfg)
        b = WindowAugmenter(cfg)
        for _ in range(10):
            self.assertEqual(a.choose_mode(), b.choose_mode())
            xa, va = a.make(_arr(1), np.ones(120, np.uint8), [(_arr(2), np.ones(120, np.uint8))])
            xb, vb = b.make(_arr(1), np.ones(120, np.uint8), [(_arr(2), np.ones(120, np.uint8))])
            np.testing.assert_allclose(xa, xb)
            np.testing.assert_array_equal(va, vb)

    def test_disabled(self):
        aug = WindowAugmenter({"enable": False, "p": 1.0})
        self.assertFalse(aug.enabled)
        self.assertFalse(aug.should_augment())


if __name__ == "__main__":
    unittest.main()
