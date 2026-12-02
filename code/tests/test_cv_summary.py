# -*- coding: utf-8 -*-
"""CV 汇总 v2 单测：空折过滤 / 多数类基线 / 分域拆解 / 指标回退。"""
import unittest

import numpy as np

from night_imu.downstream.summary import (
    aggregate_cv_summary,
    fold_fixed,
    fold_present,
    majority_fixed_macro_f1,
    micro_from_confusion,
    pooled_confusion,
    train_label_counts_from_ds,
    video_domain_map,
)


class _FakeDS:
    def __init__(self, num_classes, labels):
        self.num_classes = int(num_classes)
        self.samples = []
        for lab in labels:
            y = np.zeros(self.num_classes, np.float32)
            y[int(lab)] = 1.0
            self.samples.append({"y_whole": y})


def _rows():
    return [
        # 空折：0005 在五类下 support=0，旧逻辑会把它当 -1.0 计入
        {"fold": 1, "test_short": "0005", "test_support": 0,
         "test": {"score": -1.0}},
        {"fold": 2, "test_short": "0007", "test_support": 10,
         "test": {"macro_f1": 0.2, "macro_f1_fixed": 0.3, "n_samples": 10,
                  "confusion": [[5, 1], [2, 2]]}},
        {"fold": 3, "test_short": "0008", "test_support": 20,
         "test": {"macro_f1": 0.5, "macro_f1_fixed": 0.4, "n_samples": 20,
                  "confusion": [[8, 2], [4, 6]]}},
    ]


class TestCvSummary(unittest.TestCase):
    def test_empty_fold_excluded(self):
        s = aggregate_cv_summary(_rows())
        self.assertEqual(s["n_folds"], 3)
        self.assertEqual(s["n_folds_real"], 2)
        self.assertEqual(s["n_folds_empty"], 1)
        self.assertEqual(s["empty_folds"][0]["test_short"], "0005")
        # 真实测试窗只算 10+20，不再 max(1,n) 多算 1
        self.assertEqual(s["total_test_samples"], 30)
        self.assertEqual(s["total_test_samples_real"], 30)
        self.assertAlmostEqual(s["fixed_support_weighted_macro_f1"],
                               (0.3 * 10 + 0.4 * 20) / 30, places=6)
        self.assertAlmostEqual(s["fixed_macro_f1_real_mean"], 0.35, places=6)
        # present-only 不再被 -1.0 污染
        self.assertAlmostEqual(s["present_only_real_mean"], 0.35, places=6)
        self.assertAlmostEqual(s["test_macro_f1_mean"], 0.35, places=6)
        self.assertNotIn(-1.0, [r.get("test", {}).get("score", 0) for r in s["folds"][1:]])

    def test_majority_baseline(self):
        s = aggregate_cv_summary(
            _rows(), train_counts_by_fold={2: [30, 10], 3: [5, 25]})
        f2 = (2 * 30 / (40 + 30)) / 2      # c=30,n=40 → F1=0.857 → macro=0.4286
        f3 = (2 * 25 / (30 + 25)) / 2      # c=25,n=30 → F1=0.909 → macro=0.4545
        self.assertAlmostEqual(s["majority_baseline_fixed_mean"], (f2 + f3) / 2, places=6)
        self.assertAlmostEqual(s["majority_baseline_fixed_weighted"],
                               (f2 * 10 + f3 * 20) / 30, places=6)

    def test_domain_breakdown(self):
        s = aggregate_cv_summary(
            _rows(), domain_of_fold={1: "1105", 2: "1105", 3: "1121"})
        domains = s["domain_breakdown"]
        self.assertIn("1105", domains)
        self.assertIn("1121", domains)
        self.assertEqual(domains["1105"]["n_folds"], 1)
        self.assertEqual(domains["1105"]["n_windows"], 10)
        self.assertAlmostEqual(domains["1105"]["fixed_weighted"], 0.3, places=6)
        self.assertAlmostEqual(domains["1121"]["fixed_weighted"], 0.4, places=6)

    def test_all_empty(self):
        rows = [{"fold": 1, "test_short": "0005", "test_support": 0,
                 "test": {"score": -1.0}}]
        s = aggregate_cv_summary(rows)
        self.assertEqual(s["n_folds_real"], 0)
        self.assertEqual(s["total_test_samples"], 0)
        self.assertAlmostEqual(s["fixed_support_weighted_macro_f1"], 0.0)
        self.assertIsNone(s["pooled_confusion"])

    def test_no_folds(self):
        s = aggregate_cv_summary([])
        self.assertEqual(s["n_folds"], 0)
        self.assertEqual(s["fixed_macro_f1_real_mean"], 0.0)

    def test_fold_fixed_fallback(self):
        self.assertAlmostEqual(fold_fixed({"per_class_f1": [0.5, 0.0]}), 0.25)
        self.assertIsNone(fold_fixed({"score": -1.0}))
        self.assertIsNone(fold_fixed(None))

    def test_fold_present(self):
        self.assertAlmostEqual(fold_present({"macro_f1": 0.25}), 0.25)
        self.assertAlmostEqual(fold_present({"score": 0.5}), 0.5)
        self.assertIsNone(fold_present({"score": -1.0}))
        self.assertIsNone(fold_present({}))

    def test_micro_confusion(self):
        cm = [[5, 1], [2, 2]]
        self.assertAlmostEqual(micro_from_confusion(cm), 7 / 10)
        self.assertEqual(micro_from_confusion(None), 0.0)
        # 形状不一致时 pooled 返回 None
        self.assertIsNone(pooled_confusion([
            {"test": {"confusion": [[1, 0], [0, 1]]}},
            {"test": {"confusion": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}},
        ]))

    def test_majority_helper(self):
        self.assertAlmostEqual(majority_fixed_macro_f1([30, 10]),
                               (2 * 30 / (40 + 30)) / 2)
        self.assertEqual(majority_fixed_macro_f1([0, 0]), 0.0)
        self.assertEqual(majority_fixed_macro_f1([]), 0.0)

    def test_train_label_counts(self):
        ds = _FakeDS(3, [0, 2, 2, 1])
        self.assertEqual(train_label_counts_from_ds(ds), [1, 1, 2])

    def test_video_domain_map(self):
        import pandas as pd
        meta = pd.DataFrame({
            "video_name": ["DJI_20261105103457_0021_D.MP4",
                           "DJI_20261121095811_0012_D.MP4",
                           "OTHER.MP4"],
            "source": ["1105", "1121", ""],
        })
        mapping = video_domain_map(meta)
        self.assertEqual(mapping["DJI_20261105103457_0021_D.MP4"], "1105")
        self.assertEqual(mapping["DJI_20261121095811_0012_D.MP4"], "1121")
        self.assertEqual(mapping["OTHER.MP4"], "unknown")


if __name__ == "__main__":
    unittest.main()
