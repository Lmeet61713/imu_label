# -*- coding: utf-8 -*-
"""类条件 WGAN-GP 单测：形状/训练/采样/确定性/质量指标（CPU，小模型）。"""
import unittest

import numpy as np
import torch

from night_imu.data.gan import (
    CGANConfig,
    ConditionalWindowGAN,
    check_quality,
    evaluate_generation,
    mmd_rbf,
)


def _synthetic_data(n_per=20, n_classes=3, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(120, dtype=np.float32) / 60.0
    xs, ys = [], []
    for c in range(n_classes):
        for _ in range(n_per):
            phase = rng.uniform(0.0, 2.0 * np.pi)
            x = np.zeros((120, 6), np.float32)
            x[:, 0] = np.sin(2 * np.pi * (1 + c) * t + phase) + 0.1 * rng.standard_normal(120)
            x[:, 1] = 0.5 * np.cos(2 * np.pi * (1 + c) * t + phase) + 0.1 * rng.standard_normal(120)
            x[:, 2] = 9.8 + 0.2 * rng.standard_normal(120)
            x[:, 3:] = 0.3 * rng.standard_normal((120, 3))
            xs.append(x)
            ys.append(c)
    return np.stack(xs).astype(np.float32), np.asarray(ys, np.int64)


def _cfg(**kw):
    base = dict(z_dim=8, n_classes=3, hidden=16, steps=10, batch_size=12,
                n_critic=2, log_every=100, seed=0)
    base.update(kw)
    return CGANConfig(**base)


class TestCGAN(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.x, cls.y = _synthetic_data(n_per=20, n_classes=3, seed=0)

    def test_fit_and_sample(self):
        gan = ConditionalWindowGAN(_cfg(), device="cpu")
        hist = gan.fit(self.x, self.y, verbose=False)
        self.assertEqual(len(hist["d"]), 10)
        self.assertTrue(all(np.isfinite(hist["d"])))
        self.assertTrue(all(np.isfinite(hist["g"])))
        syn = gan.sample(np.array([0, 1, 2]), 5, seed=1)
        self.assertEqual(syn.shape, (15, 120, 6))
        self.assertTrue(np.isfinite(syn).all())

    def test_sample_deterministic(self):
        gan1 = ConditionalWindowGAN(_cfg(steps=3), device="cpu")
        gan1.fit(self.x, self.y, verbose=False)
        gan2 = ConditionalWindowGAN(_cfg(steps=3), device="cpu")
        gan2.fit(self.x, self.y, verbose=False)
        s1 = gan1.sample(np.array([1]), 4, seed=7)
        s2 = gan2.sample(np.array([1]), 4, seed=7)
        self.assertTrue(np.allclose(s1, s2))

    def test_to_phys_roundtrip(self):
        mean = np.asarray([0.1, -0.2, 9.8, 0, 0, 0], np.float32)
        std = np.asarray([1.0, 0.5, 2.0, 1.0, 1.0, 1.0], np.float32)
        gan = ConditionalWindowGAN(_cfg(), mean6=mean, std6=std, device="cpu")
        x = self.x[:4].copy()
        back = gan._to_phys(gan._to_norm(x))
        self.assertTrue(np.allclose(back, x, atol=1e-5))

    def test_mmd(self):
        x = self.x[:20].reshape(20, -1)
        self.assertLess(mmd_rbf(x, x), 1e-6)
        self.assertGreater(mmd_rbf(x, x + 5.0), 1e-4)

    def test_evaluate_and_quality(self):
        fit = np.concatenate([self.x[c * 20:c * 20 + 12] for c in range(3)])
        y_fit = np.repeat(np.arange(3), 12)
        hold = np.concatenate([self.x[c * 20 + 12:c * 20 + 20] for c in range(3)])
        y_hold = np.repeat(np.arange(3), 8)
        gan = ConditionalWindowGAN(_cfg(steps=15), device="cpu")
        gan.fit(fit, y_fit, verbose=False)
        report = evaluate_generation(gan, fit, y_fit, hold, y_hold, min_eval=8)
        self.assertIn("per_class", report)
        self.assertEqual(len(report["per_class"]), 3)
        self.assertIn("summary", report)
        passed, reasons = check_quality(report)
        self.assertIsInstance(passed, bool)
        self.assertIsInstance(reasons, list)

    def test_validation_errors(self):
        gan = ConditionalWindowGAN(_cfg(), device="cpu")
        with self.assertRaises(ValueError):
            gan.fit(np.zeros((2, 100, 6), np.float32), np.zeros(2, np.int64))
        with self.assertRaises(ValueError):
            gan.fit(np.full((2, 120, 6), np.nan, np.float32), np.zeros(2, np.int64))
        with self.assertRaises(ValueError):
            gan.fit(self.x[:4], np.asarray([0, 1, 5, 0]))
        with self.assertRaises(RuntimeError):
            gan.sample(np.array([0]), 2)


if __name__ == "__main__":
    unittest.main()
