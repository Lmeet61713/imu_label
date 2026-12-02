# -*- coding: utf-8 -*-
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from night_imu.data.downstream import (
    audit_downstream,
    build_downstream,
    clean_annotations,
)
from night_imu.downstream.dataset import DownstreamDataset
from night_imu.labels import LABELS, NUM_CLASSES, multi_hot, split_labels


def _iso(ms: int) -> str:
    return (pd.to_datetime(int(ms), unit="ms") + pd.Timedelta(hours=8)).strftime(
        "%Y-%m-%d %H:%M:%S.%f")[:-3]


def _window(win_id, video, row_start, n=120, mode="whole", left="", right="",
            whole="站", split=-1, has_boundary=0, boundary=120, partial=0,
            t0=None):
    if t0 is None:
        t0 = 1_700_000_000_000 + win_id * 60_000
    rows = []
    rows += [
        "win_id=%d" % win_id,
        "video_name=%s" % video,
        "row_start=%d" % row_start,
        "row_end=%d" % (row_start + n - 1),
        "t_start=%s" % _iso(t0),
        "t_end=%s" % _iso(t0 + (n - 1) * 16),
        "quality=ok",
        "n_rows=%d" % n,
        "mode=%s" % mode,
        "split=%d" % split,
        "split_sec=%.3f" % (split / 60.0 if split >= 0 else -1),
        "left=%s" % left,
        "right=%s" % right,
        "whole=%s" % whole,
        "window_label=%s" % (whole if mode == "whole" else "%s | %s" % (left or "未标", right or "未标")),
        "has_label=1",
        "partial=%d" % partial,
        "has_boundary=%d" % has_boundary,
        "boundary_class=%d" % boundary,
    ]
    for name in LABELS:
        rows.append("p_%s=%.4f" % (name, 0.1))
    return "\n".join(rows) + "\n", t0


class TestDownstream(unittest.TestCase):
    def _make_dataset(self, root: Path):
        raw_rows = []
        idx_rows = []
        labels = root / "labels_txt"
        labels.mkdir()
        vid = ["V1.MP4", "V2.MP4", "V3.MP4"]
        # each video: 2 whole + 1 split, separate row ranges in one CSV
        row_base = 0
        for vi, name in enumerate(vid):
            start = 1_700_000_000_000 + vi * 1_000_000
            t = np.arange(0, 3 * 120 * 1000 // 60, 1000 // 60, dtype=np.int64) + start
            x = np.random.default_rng(vi).integers(-200, 200, (len(t), 6))
            for i, tt in enumerate(t):
                raw_rows.append([int(tt), *[int(v) for v in x[i]]])
            for k in range(3):
                rid = len(idx_rows)
                rs = row_base + k * 120
                mode = "split" if k == 2 else "whole"
                lt = "走"; rt = "侧躺"
                txt, t0 = _window(
                    rid, name, rs, mode=mode,
                    left=lt if mode == "split" else "",
                    right=rt if mode == "split" else "",
                    whole="站" if mode == "whole" else "",
                    split=60 if mode == "split" else -1,
                    has_boundary=1 if mode == "split" else 0,
                    boundary=60 if mode == "split" else 120,
                    t0=int(t[k * 120]),
                )
                (labels / ("win_%06d.txt" % rid)).write_text(txt, encoding="utf-8")
                idx_rows.append({
                    "win_id": rid, "t_start_ms": int(t[k * 120]),
                    "t_end_ms": int(t[k * 120 + 119]),
                    "t_start": _iso(t[k * 120]), "t_end": _iso(t[k * 120 + 119]),
                    "video_name": name, "video_start_ms": int(start),
                    "video_offset_ms": int(t[k * 120] - start),
                    "row_start": rs, "row_end": rs + 119,
                    "n_rows": 120, "n_filled": 120, "n_missing": 0,
                    "quality": "ok",
                    "first_offset_ms": 0, "last_offset_ms": 0,
                    "static_label": "", "dynamic_label": "", "custom_label": "", "note": "",
                })
            row_base += len(t)
        # partial + unknown for cleaning audit (not in split)
        txt, t0 = _window(100, "V1.MP4", 0, mode="split", left="走", right="",
                          split=60, has_boundary=0, boundary=120, partial=1, t0=1_700_000_000_000)
        (labels / "win_000100.txt").write_text(txt, encoding="utf-8")
        txt, _ = _window(101, "V1.MP4", 120, mode="whole", whole="转圈圈",
                         t0=1_700_000_060_000)
        (labels / "win_000101.txt").write_text(txt, encoding="utf-8")

        raw = pd.DataFrame(raw_rows, columns=["t_ms", "ax", "ay", "az", "gx", "gy", "gz"])
        raw.to_csv(root / "raw.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(idx_rows).to_csv(root / "windows_index.csv", index=False, encoding="utf-8-sig")
        (root / "split.json").write_text(json.dumps({
            "train": ["V1.MP4"], "val": ["V2.MP4"], "test": ["V3.MP4"]}), encoding="utf-8")
        stats = {"mean": [0.0] * 9, "std": [1.0] * 9, "gravity_win": 61}
        (root / "stats.json").write_text(json.dumps(stats), encoding="utf-8")
        return {
            "annot_dir": str(root),
            "index_csv": str(root / "windows_index.csv"),
            "labels_dir": str(labels),
            "raw_csv": str(root / "raw.csv"),
            "split_json": str(root / "split.json"),
            "stats_path": str(root / "stats.json"),
            "out_dir": str(root / "out"),
            "data_dir": str(root / "out"),
            "min_valid": 30,
            "quality_keep": ["ok", "pad"],
        }

    def test_schema(self):
        self.assertEqual(NUM_CLASSES, 10)
        self.assertEqual(len(LABELS), 10)
        self.assertIn("趴着", LABELS)
        self.assertNotIn("转圈圈", LABELS)
        self.assertEqual(len(multi_hot(["站", "走"])), 10)

    def test_build_and_dataset(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = self._make_dataset(Path(td))
            cleaned = clean_annotations(cfg)
            self.assertGreaterEqual(len(cleaned["accepted"]), 9)
            self.assertGreaterEqual(len(cleaned["boundary"]), 3)
            audit = build_downstream(cfg, verbose=False)
            self.assertGreaterEqual(audit["n_windows"], 9)
            self.assertTrue(audit["n_boundary"] >= 3)
            checks = audit_downstream(cfg["data_dir"])
            self.assertTrue(checks["ok"], checks)
            ds = DownstreamDataset(cfg["data_dir"], "train", "baseline6")
            x9, y = ds[0]["x9"], ds[0]["y_whole"]
            self.assertEqual(tuple(x9.shape), (120, 9))
            self.assertEqual(tuple(y.shape), (10,))
            ds2 = DownstreamDataset(cfg["data_dir"], "train", "split_lr")
            item = ds2[0]
            self.assertEqual(tuple(item["boundary"].shape), ())
            self.assertEqual(tuple(item["side_mask"].shape), (2,))


if __name__ == "__main__":
    unittest.main()
