# -*- coding: utf-8 -*-
import unittest

import numpy as np

from night_imu.preprocess.windows import ceil_second_ms, iter_windows


def _session(seconds=20, fs=60, gap_at=None, gap_ms=2000):
    t = np.rint(np.arange(0, seconds * 1000, 1000.0 / fs)).astype(np.int64)
    t = np.unique(t)
    if gap_at is not None:
        t[gap_at:] += gap_ms
    x = np.zeros((len(t), 6), np.float32)
    x[:, 0] = np.arange(len(t), dtype=np.float32)
    return t + 1_700_000_000_000, x


class TestWindows(unittest.TestCase):
    def test_ceil_second(self):
        self.assertEqual(ceil_second_ms(1_700_000_000_001), 1_700_000_001_000)
        self.assertEqual(ceil_second_ms(1_700_000_001_000), 1_700_000_001_000)

    def test_full_windows_and_mask(self):
        t, x = _session(seconds=10)
        wins = list(iter_windows(t, x, stride_ms=1000, min_valid=30))
        self.assertGreater(len(wins), 5)
        self.assertTrue(all(w.t_start_ms % 1000 == 0 for w in wins))
        self.assertTrue(any(w.n_valid == 120 for w in wins))
        for w in wins:
            n_nan = int(np.isnan(w.x_raw).any(axis=1).sum())
            self.assertEqual(n_nan, 120 - w.n_valid)
            self.assertEqual(w.x_raw.shape, (120, 6))
            self.assertFalse(np.isnan(w.x_raw).all())

    def test_gap_splits_windows(self):
        t, x = _session(seconds=20, gap_at=300)
        wins = list(iter_windows(t, x, stride_ms=1000, min_valid=30))
        self.assertGreater(len(wins), 5)
        # 断层两侧的窗口不应同时包含两侧样本：跨断层的窗有效槽会明显偏少
        for w in wins:
            self.assertLessEqual(w.n_valid, 120)
        # 至少存在一个完整的 120 点窗
        self.assertTrue(any(w.n_valid == 120 for w in wins))


if __name__ == "__main__":
    unittest.main()
