# -*- coding: utf-8 -*-
"""逐视频 CV 的 val 选择：跳过小 support、优先未用过、回退策略。"""
from __future__ import annotations

import unittest

from night_imu.downstream.cv import choose_val_video


class TestCvSplit(unittest.TestCase):
    def setUp(self):
        self.shorts = ["0005", "0006", "0007", "0008", "0009"]
        self.sup = {"0005": 1, "0006": 6, "0007": 120, "0008": 80, "0009": 60}

    def test_skip_small_support(self):
        j, reason = choose_val_video(self.shorts, 0, self.sup, min_support=10)
        self.assertEqual(self.shorts[j], "0007")
        self.assertEqual(reason, "unused_supported")

    def test_prefer_unused(self):
        j, reason = choose_val_video(self.shorts, 0, self.sup, min_support=10,
                                     used={"0007"})
        self.assertEqual(self.shorts[j], "0008")
        self.assertEqual(reason, "unused_supported")

    def test_reuse_when_all_used(self):
        j, reason = choose_val_video(self.shorts, 0, self.sup, min_support=10,
                                     used={"0007", "0008", "0009"})
        self.assertEqual(reason, "reuse_supported")
        self.assertEqual(self.shorts[j], "0007")

    def test_fallback_max_support(self):
        sup = {"0005": 1, "0006": 6, "0007": 2, "0008": 4, "0009": 3}
        j, reason = choose_val_video(self.shorts, 0, sup, min_support=10)
        self.assertEqual(reason, "fallback_max_support")
        self.assertEqual(self.shorts[j], "0006")

    def test_never_returns_test(self):
        for i in range(len(self.shorts)):
            j, _ = choose_val_video(self.shorts, i, self.sup, min_support=10)
            self.assertNotEqual(i, j)

    def test_too_few(self):
        with self.assertRaises(ValueError):
            choose_val_video(["a", "b"], 0, {"a": 1, "b": 2})


if __name__ == "__main__":
    unittest.main()
