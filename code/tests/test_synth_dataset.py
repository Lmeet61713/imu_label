# -*- coding: utf-8 -*-
"""synth_bank / domain_balance 注入单测：fold-safe、标签保持、域权重。"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from night_imu.downstream.dataset import DownstreamDataset, make_loader
from night_imu.downstream.synth import SynthBank, SynthPolicy, plan_synth_counts


def _make_downstream(root: Path, n_videos: int = 3, n_win: int = 6,
                     sources: list[str] | None = None) -> str:
    """最小下游 npy 目录：five 类，V1/V2 train、V3 test（V2 也可作 val）。"""
    rng = np.random.default_rng(0)
    videos = ["V%d.MP4" % (i + 1) for i in range(n_videos)]
    rows = []
    for vi, video in enumerate(videos):
        for k in range(n_win):
            wid = vi * n_win + k
            label = "走" if (vi + k) % 2 == 0 else "站"
            rows.append({
                "win_id": wid, "video_name": video,
                "t_start_ms": 1_700_000_000_000 + wid * 1000,
                "t_start": "2026-11-05 10:00:%02d.000" % (wid % 60),
                "row_start": wid * 120, "row_end": wid * 120 + 119,
                "n_valid": 120, "quality": "ok", "mode": "whole",
                "is_split": 0, "has_boundary": 0, "boundary_frame": 120,
                "boundary_bin": 20, "label_whole": label,
                "label_left": "", "label_right": "",
                "split": "test" if vi == n_videos - 1 else "train",
                "source": (sources[vi] if sources else ""),
            })
    n = len(rows)
    out = root / "ds"
    out.mkdir()
    windows = rng.normal(0.0, 0.2, (n, 120, 6)).astype(np.float32)
    windows[:, :, 2] += 9.8
    np.save(out / "windows.npy", windows)
    np.save(out / "labels_whole.npy", np.zeros((n, 10), np.float32))
    np.save(out / "labels_left.npy", np.zeros((n, 10), np.float32))
    np.save(out / "labels_right.npy", np.zeros((n, 10), np.float32))
    np.save(out / "side_mask.npy", np.tile(np.array([1.0, 0.0], np.float32), (n, 1)))
    np.save(out / "boundary_bin.npy", np.full(n, 20, np.int64))
    np.save(out / "is_split.npy", np.zeros(n, np.int64))
    pd.DataFrame(rows).to_csv(out / "meta.csv", index=False, encoding="utf-8-sig")
    (out / "stats.json").write_text(json.dumps({
        "mean": [0.0] * 9, "std": [1.0] * 9, "gravity_win": 61}), encoding="utf-8")
    (out / "label_names.json").write_text(json.dumps({"labels": []}), encoding="utf-8")
    return str(out)


def _walk_rows(ds_path: str) -> list[dict]:
    import pandas as pd
    return pd.read_csv(Path(ds_path) / "meta.csv").to_dict("records")


class TestSynthBank(unittest.TestCase):
    def test_plan_synth_counts(self):
        y = np.asarray([0] * 30 + [1] * 10 + [2] * 5)
        plans = plan_synth_counts(y, 3, min_target=40, cap=100, max_mult=2.0,
                                  only_below=20)
        self.assertEqual(plans, {1: 30, 2: 35})  # 0 类不补；1→2*10=20<40→补30；2→40-5=35

    def test_bank_validation(self):
        with self.assertRaises(ValueError):
            SynthBank({0: np.zeros((2, 100, 6), np.float32)})
        with self.assertRaises(ValueError):
            SynthBank({0: np.full((2, 120, 6), np.nan, np.float32)})
        with self.assertRaises(ValueError):
            SynthPolicy.from_dict({"mode": "bad"})

    def test_maybe_sample(self):
        bank = SynthBank({2: np.full((3, 120, 6), 0.5, np.float32)},
                         {"p": 1.0, "mode": "replace", "seed": 0})
        x = bank.maybe_sample(2)
        self.assertIsNotNone(x)
        self.assertTrue(np.allclose(x, 0.5))
        self.assertIsNone(bank.maybe_sample(1))
        s = bank.summary()
        self.assertEqual(s["used_per_class"][2], 1)


class TestSynthDataset(unittest.TestCase):
    def test_synth_only_on_train(self):
        with tempfile.TemporaryDirectory() as td:
            path = _make_downstream(Path(td))
            bank = SynthBank({2: np.full((4, 120, 6), 0.5, np.float32)},
                             {"p": 1.0, "mode": "replace", "seed": 0})
            base = DownstreamDataset(path, "train", "baseline6",
                                     label_set="five_merge_sit_stand")
            ds = DownstreamDataset(path, "train", "baseline6",
                                   label_set="five_merge_sit_stand", synth_bank=bank)
            # 找到标签为 走（five 索引 2）的样本
            idx = None
            for i in range(len(ds)):
                y = ds[i]["y_whole"]
                if int(np.argmax(y)) == 2:
                    idx = i
                    break
            self.assertIsNotNone(idx)
            self.assertTrue(np.allclose(ds[idx]["x9"][:6].numpy(), 0.5))
            self.assertFalse(np.allclose(ds[idx]["x9"][:6].numpy(),
                                         base[idx]["x9"][:6].numpy()))
            # val/test 传 synth_bank 必须报错（防止泄漏）
            for split in ("val", "test"):
                with self.assertRaises(ValueError):
                    DownstreamDataset(path, split, "baseline6",
                                      label_set="five_merge_sit_stand",
                                      synth_bank=bank)

    def test_synth_mix_mode(self):
        with tempfile.TemporaryDirectory() as td:
            path = _make_downstream(Path(td))
            bank = SynthBank({2: np.full((2, 120, 6), 0.5, np.float32)},
                             {"p": 1.0, "mode": "mix", "seed": 0})
            ds = DownstreamDataset(path, "train", "baseline6",
                                   label_set="five_merge_sit_stand", synth_bank=bank)
            base = DownstreamDataset(path, "train", "baseline6",
                                     label_set="five_merge_sit_stand")
            idx = next(i for i in range(len(ds)) if int(np.argmax(ds[i]["y_whole"])) == 2)
            real = base[idx]["x9"][:6].numpy()
            got = ds[idx]["x9"][:6].numpy()
            self.assertTrue(np.allclose(got, 0.5 * real + 0.5 * 0.5, atol=1e-6))

    def test_synth_deterministic(self):
        with tempfile.TemporaryDirectory() as td:
            path = _make_downstream(Path(td))
            bank1 = SynthBank({2: np.full((4, 120, 6), 0.3, np.float32)},
                              {"p": 1.0, "mode": "replace", "seed": 0})
            bank2 = SynthBank({2: np.full((4, 120, 6), 0.3, np.float32)},
                              {"p": 1.0, "mode": "replace", "seed": 0})
            ds1 = DownstreamDataset(path, "train", "baseline6",
                                    label_set="five_merge_sit_stand", synth_bank=bank1)
            ds2 = DownstreamDataset(path, "train", "baseline6",
                                    label_set="five_merge_sit_stand", synth_bank=bank2)
            for i in range(len(ds1)):
                self.assertTrue(np.allclose(ds1[i]["x9"].numpy(), ds2[i]["x9"].numpy()))


class TestDomainBalance(unittest.TestCase):
    def test_weights_two_domains(self):
        with tempfile.TemporaryDirectory() as td:
            path = _make_downstream(Path(td), n_videos=3, n_win=4,
                                    sources=["1105", "1121", "1121"])
            ds = DownstreamDataset(path, "train", "baseline6",
                                   label_set="five_merge_sit_stand",
                                   domain_balance={"enable": True,
                                                   "ratio": {"1105": 1.0, "1121": 3.0}})
            self.assertIsNotNone(ds.sample_weights)
            self.assertEqual(len(ds.sample_domains), len(ds))
            # 训练集 1105:1121 = 4:4；目标份额 1:3 → 权重比 3（归一化常数不影响比值）
            w = ds.sample_weights
            d = np.asarray(ds.sample_domains)
            self.assertAlmostEqual(float(w[d == "1121"].mean()) /
                                   float(w[d == "1105"].mean()), 3.0, places=5)
            loader = make_loader(ds, batch_size=4, sampler=None)
            batch = next(iter(loader))
            self.assertIn("x9", batch)

    def test_single_domain_disabled(self):
        with tempfile.TemporaryDirectory() as td:
            path = _make_downstream(Path(td), n_videos=3, n_win=4,
                                    sources=["1105", "1105", "1105"])
            ds = DownstreamDataset(path, "train", "baseline6",
                                   label_set="five_merge_sit_stand",
                                   domain_balance={"enable": True})
            self.assertIsNone(ds.sample_weights)


if __name__ == "__main__":
    unittest.main()
