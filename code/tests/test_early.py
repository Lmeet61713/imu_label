# -*- coding: utf-8 -*-
"""EarlyStopper：min/max、耐心计数、min_delta。"""
from __future__ import annotations

import unittest

from night_imu.early import EarlyStopper


class TestEarlyStopper(unittest.TestCase):
    def test_max_patience(self):
        s = EarlyStopper(patience=2, min_delta=0.0, mode="max")
        self.assertFalse(s.step(0.5))   # best
        self.assertFalse(s.step(0.4))   # bad 1
        self.assertTrue(s.step(0.3))    # bad 2 -> stop
        self.assertTrue(s.stopped)
        self.assertEqual(s.best, 0.5)

    def test_min_improvement_resets(self):
        s = EarlyStopper(patience=2, min_delta=0.1, mode="min")
        self.assertFalse(s.step(1.0))
        self.assertFalse(s.step(0.95))  # 未超过 min_delta -> bad 1
        self.assertFalse(s.step(0.8))   # 改善 -> 重置
        self.assertEqual(s.best, 0.8)
        self.assertFalse(s.step(0.85))  # bad 1
        self.assertTrue(s.step(0.9))    # bad 2 -> stop

    def test_bad_mode(self):
        with self.assertRaises(ValueError):
            EarlyStopper(mode="up")


if __name__ == "__main__":
    unittest.main()
