# -*- coding: utf-8 -*-
"""单窗推理单测：9/10 通道装配、txt 行号 → 原表窗口、无 npy 断言、真实产物集成。"""
import datetime as dt
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from night_imu.downstream import infer as ni
from night_imu.downstream.dataset import DownstreamDataset
from night_imu.downstream.model import build_downstream_model
from night_imu.preprocess.channels import (
    build_input_np,
    build_input_np_legacy10,
    fill_missing,
    normalize_np,
)
from night_imu.preprocess.sessions import read_session
from night_imu.data.downstream import extract_window, read_label_txt

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _win_true() -> np.ndarray:
    rng = np.random.RandomState(0)
    x = rng.randn(120, 6).astype(np.float32)
    x[10:14] = np.nan
    return x


class TestModelInput(unittest.TestCase):
    def test_9ch(self):
        xw = _win_true()
        mean = np.zeros(9, np.float32)
        std = np.ones(9, np.float32)
        x = ni.load_model_input(xw, in_ch=9, mean=mean, std=std)
        self.assertEqual(x.shape, (120, 9))
        ref = normalize_np(build_input_np(fill_missing(xw)), mean, std)
        self.assertTrue(np.allclose(x, ref))

    def test_10ch_legacy(self):
        xw = _win_true()
        mean = np.zeros(10, np.float32)
        std = np.ones(10, np.float32)
        valid = (~np.isnan(xw).any(axis=1)).astype(np.uint8)
        x = ni.load_model_input(xw, in_ch=10, mean=mean, std=std)
        self.assertEqual(x.shape, (120, 10))
        x6z = np.nan_to_num(xw, nan=0.0).astype(np.float32)
        ref = build_input_np_legacy10(x6z, valid, 61) * valid[:, None]
        self.assertTrue(np.allclose(x, ref))
        # 无效槽整行为 0（含 valid 通道），有效槽 valid=1
        self.assertTrue(np.all(x[10:14] == 0))
        self.assertTrue(np.allclose(x[:10, 9], 1.0))

    def test_bad_in_ch(self):
        with self.assertRaises(ni.InferError):
            ni.load_model_input(_win_true(), in_ch=7,
                                mean=np.zeros(9, np.float32), std=np.ones(9, np.float32))


class TestSyntheticProject(unittest.TestCase):
    """合成一个最小项目：txt + index_meta + 原表 + 模型 config/best.pt/stats。"""

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)
        r = self.root
        t0 = 1793865370000
        self.t_ms = [t0 + round(i * 1000.0 / 60) for i in range(140)]
        sess = r / "data/nov/03_x/sess.csv"
        lines = ["t_ms,ax,ay,az,gx,gy,gz"]
        rng = np.random.RandomState(1)
        for t in self.t_ms:
            lines.append("%d,%d,%d,%d,%d,%d,%d" % (
                t, 16384 + rng.randint(-50, 50), rng.randint(-50, 50), rng.randint(-50, 50),
                rng.randint(-100, 100), rng.randint(-100, 100), rng.randint(-100, 100)))
        sess.parent.mkdir(parents=True, exist_ok=True)
        sess.write_text("\n".join(lines) + "\n", encoding="utf-8")

        row_start, row_end = 5, 124
        stamp = dt.datetime.fromtimestamp((self.t_ms[row_start] / 1000.0) + 8 * 3600,
                                          dt.timezone.utc)
        t_start = stamp.strftime("%Y-%m-%d %H:%M:%S.") + "%03d" % (stamp.microsecond // 1000)
        ann = r / "data/annot/proj"
        (ann / "labels_txt").mkdir(parents=True, exist_ok=True)
        self.txt = ann / "labels_txt/win_000005.txt"
        self.txt.write_text(
            "win_id=5\nvideo_name=v.mp4\nrow_start=%d\nrow_end=%d\n"
            "t_start=%s\nquality=ok\nn_rows=120\nmode=whole\nwhole=走\n"
            "has_label=1\npartial=0\nhas_boundary=0\nboundary_class=120\n"
            % (row_start, row_end, t_start), encoding="utf-8")
        (ann / "index_meta.json").write_text(
            json.dumps({"data": {"path": "data/nov/03_x/sess.csv"}}), encoding="utf-8")

        # 用真实 120×6 窗口算 stats，并保存一个 9ch 模型
        t_ms, x_raw = read_session(sess)
        from night_imu.preprocess.channels import to_physical
        xw = extract_window(t_ms, to_physical(x_raw), row_start, row_end)
        x9 = build_input_np(fill_missing(xw))
        self.stats9 = {"mean": x9.mean(0).tolist(), "std": (x9.std(0) + 1e-3).tolist(),
                       "gravity_win": 61}
        self.stats10 = {"mean": self.stats9["mean"] + [0.0],
                        "std": self.stats9["std"] + [1.0], "gravity_win": 61}
        (r / "stats9.json").write_text(json.dumps(self.stats9), encoding="utf-8")
        (r / "stats10.json").write_text(json.dumps(self.stats10), encoding="utf-8")

        for in_ch, nc in ((9, 5), (10, 5)):
            cfg = {
                "config": {"downstream": {"label_set": "five_merge_sit_stand", "epochs": 10},
                           "data_dir": "data/nov/03_x"},
                "mode": "baseline6",
                "mode_cfg": {"encoder": "tcn", "in_ch": in_ch, "width": 16, "blocks": 2,
                             "kernel": 3, "dropout": 0.1, "encoder_ckpt": "",
                             "freeze_encoder": False},
                "label_set": "five_merge_sit_stand",
                "num_classes": nc,
            }
            cfg_dir = r / ("posttrain/runs/demo_%dch/baseline6" % in_ch)
            cfg_dir.mkdir(parents=True, exist_ok=True)
            (cfg_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            model = build_downstream_model(cfg["mode_cfg"], "baseline6", num_classes=nc)
            torch.save(model.state_dict(), cfg_dir / "best.pt")
            (cfg_dir / "test.json").write_text(json.dumps({"macro_f1": 0.1}), encoding="utf-8")
            nested = cfg["config"]
            nested["stats_path"] = "stats%d.json" % in_ch
            (cfg_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    def tearDown(self):
        self._td.cleanup()

    def _run(self, in_ch):
        cfg = self.root / ("posttrain/runs/demo_%dch/baseline6/config.json" % in_ch)
        return ni.run_inference(cfg, self.txt, root=self.root)

    def test_9ch_inference_and_checks(self):
        res = self._run(9)
        self.assertTrue(res["ok"])
        self.assertEqual(res["run"]["in_ch"], 9)
        self.assertEqual(res["run"]["arch"], "tcn")
        labels = [p["label"] for p in res["prediction"]["probs"]]
        self.assertEqual(labels, ["站/坐", "侧躺", "走", "跑", "跳"])
        self.assertIn(res["prediction"]["label"], labels)
        probs = res["prediction"]["probs"]
        self.assertEqual(len(probs), 5)
        self.assertAlmostEqual(sum(p["p"] for p in probs), 1.0, places=4)
        self.assertEqual(res["window"]["row_start"], 5)
        self.assertTrue(res["window"]["checks"]["n_rows_ok"])
        self.assertTrue(res["window"]["checks"]["slots_ok"])
        self.assertEqual(res["txt"]["gt_single"], "走")

    def test_10ch_inference(self):
        res = self._run(10)
        self.assertTrue(res["ok"])
        self.assertEqual(res["run"]["in_ch"], 10)
        self.assertEqual(len(res["prediction"]["probs"]), 5)

    def test_no_npy_read(self):
        """推理路径不得读取任何 npy。"""
        from unittest import mock
        with mock.patch("numpy.load", side_effect=AssertionError("inference must not read npy")):
            self._run(9)

    def test_row_out_of_range(self):
        txt = self.txt.parent / "win_000006.txt"
        txt.write_text(self.txt.read_text(encoding="utf-8")
                       .replace("win_id=5", "win_id=6")
                       .replace("row_end=124", "row_end=9999"), encoding="utf-8")
        cfg = self.root / "posttrain/runs/demo_9ch/baseline6/config.json"
        with self.assertRaises(ni.InferError) as ctx:
            ni.run_inference(cfg, txt, root=self.root)
        self.assertEqual(ctx.exception.stage, "extract_window")

    def test_missing_raw_csv(self):
        (self.root / "data/nov/03_x/sess.csv").unlink()
        (self.root / "data/annot/proj/index_meta.json").unlink()
        cfg = self.root / "posttrain/runs/demo_9ch/baseline6/config.json"
        with self.assertRaises(ni.InferError) as ctx:
            ni.run_inference(cfg, self.txt, root=self.root)
        self.assertEqual(ctx.exception.stage, "resolve_csv")


class TestRealProjectInference(unittest.TestCase):
    """真实产物集成（只读、CPU；缺产物时跳过）。"""

    RUN = PROJECT_ROOT / "posttrain/runs/cv_five_v6/baseline_five_v6/0007/baseline6/config.json"
    TXT = PROJECT_ROOT / "data/annot/20261105_103008/labels_txt/win_000732.txt"

    @unittest.skipUnless(RUN.is_file() and TXT.is_file(), "缺真实产物")
    def test_real_inference(self):
        res = ni.run_inference(str(self.RUN), str(self.TXT))
        self.assertTrue(res["ok"])
        self.assertEqual(res["prediction"]["label"], "走")
        self.assertEqual(res["run"]["arch"], "tcn")
        self.assertEqual(res["txt"]["video_status"], "honest")
        self.assertTrue(res["window"]["checks"]["n_rows_ok"])
        self.assertTrue(res["window"]["checks"]["slots_ok"])

    @unittest.skipUnless(
        (PROJECT_ROOT / "posttrain/data/frozen_v6/downstream/windows.npy").is_file()
        and TXT.is_file(), "缺 frozen_v6 下游 npy")
    def test_row_index_matches_training_window(self):
        """txt 行号重建的窗口必须与训练侧下游 npy 同 win_id 行逐元素一致（NaN 视相等）。"""
        import pandas as pd
        data_dir = PROJECT_ROOT / "posttrain/data/frozen_v6/downstream"
        meta = pd.read_csv(data_dir / "meta.csv", encoding="utf-8-sig")
        win_id = int(read_label_txt(self.TXT)["win_id"])
        row = meta.index[meta["win_id"] == win_id]
        self.assertEqual(len(row), 1)
        frozen = np.load(data_dir / "windows.npy", mmap_mode="r")[int(row[0])]

        index_meta = json.loads((PROJECT_ROOT / "data/annot/20261105_103008/index_meta.json")
                                .read_text(encoding="utf-8"))
        raw = PROJECT_ROOT / index_meta["data"]["path"]
        kv = read_label_txt(self.TXT)
        t_ms, x_raw = read_session(raw)
        from night_imu.preprocess.channels import to_physical
        rebuilt = extract_window(t_ms, to_physical(x_raw),
                                 int(kv["row_start"]), int(kv["row_end"]))
        self.assertTrue(np.allclose(rebuilt, np.asarray(frozen), equal_nan=True))


if __name__ == "__main__":
    unittest.main()
