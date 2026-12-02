# -*- coding: utf-8 -*-
"""多来源语料构建：11/05 只保留未标窗、val 尾部切分、audit 字段。"""
from __future__ import annotations

import csv
import json
import os
import tempfile
import unittest
from pathlib import Path

from night_imu.data.corpus import build_corpus

T0 = 1_764_000_000_000  # 整秒


def _write_session(path: Path, seconds: int = 120, fs: int = 60, t0: int = T0) -> None:
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_ms", "ax", "ay", "az", "gx", "gy", "gz", "mx", "my", "mz", "seq"])
        for i in range(seconds * fs):
            t = t0 + int(round(i * 1000.0 / fs))
            w.writerow([t, 100, -50, 4096, 0, 0, 0, -15000, 4000, 1500, ""])


def _write_annot(annot: Path, t_start: int) -> None:
    (annot / "labels_txt").mkdir(parents=True)
    (annot / "labels_txt" / "win_000001.txt").write_text(
        "win_id=1\nmode=whole\nwindow_label=站\n", encoding="utf-8")
    with open(annot / "windows_index.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["win_id", "t_start_ms", "t_end_ms"])
        w.writerow([1, t_start, t_start + 2000])


class TestCorpusSources(unittest.TestCase):
    def test_unlabeled_kept_and_tail_val(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sess = root / "20261105_103008.csv"
            _write_session(sess)
            annot = root / "annot"
            _write_annot(annot, T0 + 10_000)
            out = root / "corpus"
            cfg = {"data": {
                "sources": [{"file": str(sess), "tag": "annot1105",
                             "exclude_labeled": str(annot)}],
                "val_ratio": 0.2, "val_mode": "tail", "val_exclude_sessions": [],
                "stride_ms": 1000, "min_valid": 30, "gravity_win": 61,
                "seed": 42, "out_dir": str(out),
            }}
            audit = build_corpus(cfg, verbose=False)
            # 120 个候选窗，标注区间 [10s,12s) 覆盖 start=9/10/11 三个窗；
            # 末尾 start=119 的窗只剩 60 个采样点（连续缺口 60 > max_gap_slots=10）被剔除
            self.assertEqual(audit["n_windows"], 116)
            self.assertEqual(audit["n_excluded_labeled"], 3)
            self.assertTrue(audit["has_1105_unlabeled"])
            self.assertEqual(audit["n_1105_windows"], 116)
            n_val = int(round(116 * 0.2))
            self.assertEqual(audit["split_counts"]["val"], n_val)
            self.assertEqual(audit["split_counts"]["train"], 116 - n_val)
            self.assertEqual(audit["stats_source_windows"], 116 - n_val)

            import pandas as pd
            meta = pd.read_csv(out / "meta.csv", encoding="utf-8-sig")
            self.assertIn("source", meta.columns)
            self.assertTrue((meta["source"] == "annot1105").all())
            starts = meta["t0_ms"].to_numpy()
            # tail split：val 是最后 n_val 个窗
            self.assertTrue((meta["split"].to_numpy()[-n_val:] == "val").all())
            self.assertTrue((starts == sorted(starts)).all())
            on_disk = json.loads((out / "audit.json").read_text(encoding="utf-8"))
            self.assertEqual(on_disk["n_windows"], 116)
            self.assertEqual(on_disk["n_excluded_labeled"], 3)

    def test_val_sessions_backcompat(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_session(root / "20261107_091215.csv", seconds=40)
            _write_session(root / "20261107_101500.csv", seconds=40, t0=T0 + 3_600_000)
            out = root / "corpus"
            cfg = {"data": {
                "sessions_dir": str(root), "sessions_glob": "2026*.csv",
                "val_sessions": ["20261107_091215"],
                "stride_ms": 1000, "min_valid": 30, "gravity_win": 61,
                "out_dir": str(out),
            }}
            audit = build_corpus(cfg, verbose=False)
            self.assertGreater(audit["split_counts"].get("train", 0), 0)
            self.assertGreater(audit["split_counts"]["val"], 0)
            self.assertFalse(audit["has_1105_unlabeled"])


if __name__ == "__main__":
    unittest.main()
